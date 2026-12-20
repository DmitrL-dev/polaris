// Clock context is part of the graph state, not execution authority.
impl GraphLife {
    pub(super) fn clock_profile(&self)->Option<super::temporal::ClockPolicy>{self.clock_v1}
    pub(super) fn temporal_horizon(&self)->Result<usize,String>{
        self.horizon_for(self.clock_v1)
    }
    pub(super) fn horizon_for(&self,expected:Option<super::temporal::ClockPolicy>)->Result<usize,String>{
        use super::temporal::ClockPolicy;
        let before=u32::try_from(self.t()).map_err(|_|"clock out of u32 range")?;
        match (self.clock_v1,expected) {
            (None,None)=>ck_need(self.t()<=H,"legacy clock range")?,
            (None,Some(ClockPolicy::Rolling399After400{}))=>{
                ck_need(self.t()==H && self.supports_receipt_timing(),"continuation activation boundary")?;
            },
            (Some(ClockPolicy::Rolling399After400{}),Some(ClockPolicy::Rolling399After400{}))=>{
                ck_need(self.t()>H && self.supports_receipt_timing(),"continued clock range")?;
            },
            _=>return Err("clock profile conflict".into()),
        }
        let clock=expected.unwrap_or(ClockPolicy::Fixed400{});
        usize::try_from(clock.valuation_end(before)?).map_err(|_|"horizon out of usize range".into())
    }
    fn validate_clock(&self)->Result<(),String>{
        self.temporal_horizon().map(|_|())
    }
    // Validate the old receipt BEFORE persisting the new clock at the 400->401 boundary.
    pub(super) fn cycle_intent_context(&mut self,view:ExecutorView,
        gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>,receipt_first:bool,
        incoming:Option<(&ReceiptAnchor,&[u8],&OutcomeReceipt)>,
        expected:Option<super::temporal::ClockPolicy>,model_end:Option<usize>)
        ->Result<(GraphStep,Option<ReceiptConsumption>,Option<IntentAttempt>),String>{
        self.cycle_intent_environment_context(view,gate,receipt_first,incoming,expected,model_end,None)
    }
    pub(super) fn cycle_intent_environment_context(&mut self,view:ExecutorView,
        gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>,receipt_first:bool,
        incoming:Option<(&ReceiptAnchor,&[u8],&OutcomeReceipt)>,
        expected:Option<super::temporal::ClockPolicy>,model_end:Option<usize>,environment:Option<&EnvironmentSpec>)
        ->Result<(GraphStep,Option<ReceiptConsumption>,Option<IntentAttempt>),String>{
        self.check_environment_context(environment)?;
        if let Some(spec)=environment {
            self.validate_checkpoint_state()?;
            rc_need(model_end.is_none() && receipt_first && expected.is_some(),"CENV1 requires physical receipt-first context")?;
            let (anchor,_,_)=incoming.ok_or("CENV1 requires a committed incoming receipt")?;
            rc_need(anchor.identity==spec.identity,"CENV1 incoming owner")?;
            if self.environment_v1.is_none() {
                rc_need(anchor.history_sha256==spec.anchor_event_sha256 && anchor.body_sha256==spec.anchor_body_sha256,
                    "CENV1 incoming activation anchor")?;
            }
        }
        let horizon=self.horizon_for(expected)?;
        let end=model_end.unwrap_or(horizon);
        rc_need(end<=horizon && self.t()<end && !self.dead(),"terminal/model clock bound")?;
        rc_need(expected.is_none() || receipt_first,"continued profile requires receipt-first learner")?;
        let receipt=if let Some((anchor,event,r))=incoming {
            let exact=self.receipt_from_committed(anchor,event)?;
            rc_need(*r==exact,"receipt conflict/owner/world")?;
            Some((anchor.current_epoch,exact,self.receipt_hm_hash()?,self.atp()>BASE))
        }else{None};
        // Validate the old receipt against the old graph BEFORE adding physical environment state.
        if let Some(spec)=environment {
            if self.environment_v1.is_none(){self.environment_v1=Some(EnvironmentState::new(spec)?);}
        }
        let(step,attempt)=self.cycle_intent_environment(view,gate,receipt_first,end)?;
        self.clock_v1=expected;
        self.validate_clock()?;
        self.check_environment_context(environment)?;
        let consumption=receipt.map(|(epoch,receipt,hm_before,delivered)|{
            Ok::<_,String>(ReceiptConsumption{schema:"polaris-receipt-consumption-v1".into(),receipt,
                consumer_cycle:self.t(),consumer_epoch:epoch,observation_delivered:delivered,
                hm_before_sha256:hm_before,hm_after_sha256:self.receipt_hm_hash()?})
        }).transpose()?;
        Ok((step,consumption,attempt))
    }
}
