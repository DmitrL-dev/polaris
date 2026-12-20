// NTRANSFER1 (polaris_program/native_transfer_v1/PROTOCOL_RU.md): the accepted dry policy NoNeed + TwoLeg
// (NCULT1: no need gate on the B6 lifetime cultivation rule; NTWO1: exploration only with a funded own return quote to
// known positive food). Not applied by any existing birth path; a future owner kind must call it explicitly.
impl GraphLife {
    pub(super) fn set_policy_nt2(&mut self) {
        if let GenMind::Child(c) = &mut self.life {
            c.agent.expected_need = false;
            c.agent.two_leg = true;
        }
    }
}
// NPLIFE1: the heritage as JSON, for the blocking check that the stand heritage equals the native g1 heritage (k = 1392).
impl Heritage {
    pub(super) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"inherit": &self.0, "filter": &self.1})
    }
}
// NSLIFE1 (native_self_life_v1/PROTOCOL_RU.md): the policy triple and the imagination copy of NSELF1
// (native_self_policy_v1/SOURCE_SELF.diff). `imagine` copies the whole own life, replaces the true world by one sampled
// from the agent's own knowledge (`sample_world`, belief = true), removes the poison swap and sets the policy triple.
impl GraphLife {
    pub(super) fn policy_flags(&self) -> [bool; 3] {
        match &self.life {
            GenMind::Child(c) => [c.agent.expected_need, c.agent.two_leg, c.agent.v3_caution],
            GenMind::Parent(p) => [p.agent.expected_need, p.agent.two_leg, p.agent.v3_caution],
        }
    }
    pub(super) fn set_flags(&mut self, f: [bool; 3]) {
        if let GenMind::Child(c) = &mut self.life {
            c.agent.expected_need = f[0];
            c.agent.two_leg = f[1];
            c.agent.v3_caution = f[2];
        }
    }
    pub(super) fn imagine(&self, seed: &str, f: [bool; 3]) -> GraphLife {
        self.reject_environment_model().expect("Active physical environment cannot be imagined");
        let mut bytes = Vec::new();
        ciborium::into_writer(self, &mut bytes).expect("own life serializes");
        let mut g: GraphLife = ciborium::from_reader(bytes.as_slice()).expect("own life deserializes");
        if let GenMind::Child(c) = &mut g.life {
            let mut u = stand::Uniforms::new(stand::seed_of(seed));
            c.sim.w = sample_world(&c.agent, c.sim.t, &mut u, true);
            c.tp = usize::MAX / 4;
        }
        g.set_flags(f);
        g
    }
}
