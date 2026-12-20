// NLINEAGE1 (polaris_program/native_lineage_v1/PROTOCOL_RU.md): the dry additions of NBCULT1 (BeliefCult), NSWAP1
// (full-belief imagination) and NBHERIT1 (heritage with the poison belief), for the lineage owners lg2 and lg3 only.
// NSLIFE1's triple (need gate, TwoLeg, B4) in `policy_flags` / `set_flags` / `imagine` stays as it is for schild; the
// lineage triple is (need gate, TwoLeg, BeliefCult).
impl HMix {
    /// NBCULT1: the belief's expected safe share of the rest of life by kind (`predict` with the learned hazard).
    fn safe_fraction(&self, remaining: usize) -> [f64; 2] {
        if remaining == 0 {
            return [0.0; 2];
        }
        let mut f = HMix { b: self.b, zero: 0 };
        let mut s = [0.0f64; 2];
        for _ in 0..remaining {
            f.predict();
            let p = f.p();
            s[0] += 1.0 - p[0];
            s[1] += 1.0 - p[1];
        }
        [s[0] / remaining as f64, s[1] / remaining as f64]
    }
    /// NBHERIT1: P(X = x) summed over the h grid and normalised (TEMPLATE if the belief carries no mass).
    fn marginal(&self) -> [f64; 4] {
        let m: [f64; 4] = std::array::from_fn(|x| (0..4).map(|j| self.b[j][x]).sum());
        let z: f64 = m.iter().sum();
        if z > 0.0 && z.is_finite() { m.map(|v| v / z) } else { TEMPLATE }
    }
}
impl GraphLife {
    pub(super) fn lineage_flags(&self) -> [bool; 3] {
        match &self.life {
            GenMind::Child(c) => [c.agent.expected_need, c.agent.two_leg, c.agent.belief_cult],
            GenMind::Parent(p) => [p.agent.expected_need, p.agent.two_leg, p.agent.belief_cult],
        }
    }
    pub(super) fn set_lineage_flags(&mut self, f: [bool; 3]) {
        if let GenMind::Child(c) = &mut self.life {
            c.agent.expected_need = f[0];
            c.agent.two_leg = f[1];
            c.agent.belief_cult = f[2];
        }
    }
    /// NSWAP1 Self2: a copy of the own life in a world sampled from the own knowledge (`sample_world`, belief = true),
    /// the built-in swap removed, and a pair (h_j, poison state x) drawn from the joint HMix belief b[j][x]: the poison is
    /// set by the bits of x, and h_j is returned for the caller's own Markov swaps tick by tick.
    pub(super) fn imagine_full(&self, seed: &str, f: [bool; 3]) -> (GraphLife, f64) {
        self.reject_environment_model().expect("Active physical environment cannot be imagined");
        let mut bytes = Vec::new();
        ciborium::into_writer(self, &mut bytes).expect("own life serializes");
        let mut g: GraphLife = ciborium::from_reader(bytes.as_slice()).expect("own life deserializes");
        let mut h = 0.0;
        if let GenMind::Child(c) = &mut g.life {
            let mut u = stand::Uniforms::new(stand::seed_of(seed));
            c.sim.w = sample_world(&c.agent, c.sim.t, &mut u, true);
            c.tp = usize::MAX / 4;
            let total: f64 = c.hm.b.iter().flatten().sum();
            let mut r = u.next() * total;
            let (mut jj, mut xx) = (0usize, 0usize);
            'pick: for j in 0..4 {
                for x in 0..4 {
                    jj = j;
                    xx = x;
                    r -= c.hm.b[j][x];
                    if r <= 0.0 {
                        break 'pick;
                    }
                }
            }
            h = H_GRID[jj];
            c.sim.w.tox = [bit(xx, 0) == 1, bit(xx, 1) == 1];
        }
        g.set_lineage_flags(f);
        (g, h)
    }
    pub(super) fn swap_imagined_poison(&mut self) {
        if let GenMind::Child(c) = &mut self.life {
            c.sim.w.tox.swap(0, 1);
        }
    }
    /// NBHERIT1: the snapshot and a filter whose prior is the child's HMix marginal over X; a parent leaves its filter.
    pub(super) fn heritage_with_belief(&self) -> Heritage {
        match &self.life {
            GenMind::Parent(p) => Heritage(p.agent.snapshot(), p.f),
            GenMind::Child(c) => Heritage(c.agent.snapshot(), Filter { prior: c.hm.marginal(), ..Filter::default() }),
        }
    }
    pub(super) fn belief_marginal(&self) -> Option<[f64; 4]> {
        match &self.life {
            GenMind::Parent(_) => None,
            GenMind::Child(c) => Some(c.hm.marginal()),
        }
    }
}
/// NLINEAGE1: the first `n` uniforms of the stand stream of `seed` (the imagined swaps of NSWAP1 Self2).
pub(super) fn nl1_draws(seed: &str, n: usize) -> Vec<f64> {
    let mut u = stand::Uniforms::new(stand::seed_of(seed));
    (0..n).map(|_| u.next()).collect()
}
