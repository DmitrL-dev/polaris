// NDECIDE1: proposal state is not an execution receipt or an authority token.
#[must_use]
struct DecisionDraft<'a> {
    agent: &'a mut Agent,
    action: Action,
    node: usize,
    tick: usize,
    kind: Option<usize>,
    intent: Option<IntentProposal>,
}
impl Agent {
    fn propose(&mut self, o: &Obs) -> DecisionDraft<'_> {
        self.observe(o);
        let action = self.choose_observed(o);
        DecisionDraft { agent: self, action, node: o.node, tick: o.t,
            kind: o.src.map(|s| s.0), intent: None }
    }

    // Compatibility for legacy scientific helpers; the admitted A1 path below
    // supplies its gate explicitly. This wrapper grants no native authority.
    fn act(&mut self, o: &Obs) -> Action {
        self.propose(o).admit(&mut |_| Ok(())).expect("legacy admission")
    }
}
impl DecisionDraft<'_> {
    fn admit(self, gate: &mut dyn FnMut(Action) -> Result<(), String>) -> Result<Action, String> {
        gate(self.action)?;
        match self.action {
            Action::Inspect => self.agent.pending_inspect = Some((self.node, self.tick)),
            Action::Harvest => {
                if let Some(k) = self.agent.srcs[self.node].as_mut() {
                    k.harvested = Some(self.tick);
                    k.cult_h = k.cultivated;
                }
                self.agent.pending_harvest = self.kind;
            }
            _ => {}
        }
        Ok(self.action)
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct DispatchAttempt {
    pub(super) proposed: String,
    pub(super) admitted: bool,
    pub(super) error: Option<String>,
}
impl GraphLife {
    // Only an in-process admission boundary. Caller must durably journal actual
    // dispatch/settlement before using this interface in a crash-recoverable owner.
    pub(super) fn cycle_admitted(&mut self,
        gate: &mut dyn FnMut(Action) -> Result<(), String>) -> (GraphStep, Option<DispatchAttempt>) {
        assert!(self.environment_v1.is_none(), "CENV1 requires physical context");
        let mut attempt = None;
        let mut record_gate = |a| {
            assert!(attempt.is_none(), "one proposal per cycle");
            let result = gate(a);
            attempt = Some(DispatchAttempt { proposed: format!("{a:?}"),
                admitted: result.is_ok(), error: result.as_ref().err().cloned() });
            result
        };
        let performed = match &mut self.life {
            GenMind::Parent(p) => p.cycle_admitted(&mut record_gate),
            GenMind::Child(c) => c.cycle_admitted(&mut record_gate),
        };
        let step = self.view(performed.map_or_else(|| "DeadAtBase".into(), |a| format!("{a:?}")));
        (step, attempt)
    }
}
