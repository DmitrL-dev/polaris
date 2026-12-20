// NREPAIR1: receipt processing precedes admission; a service fee is not an observation.
impl GraphLife {
    pub(super) fn cycle_gated(&mut self, gate:&mut dyn FnMut(&str)->Result<(),String>)
        -> (GraphStep,Option<DispatchAttempt>) {
        self.cycle_admitted(&mut |a|gate(&format!("{a:?}")))
    }
    pub(super) fn cycle_from_receipt_gated(&mut self, anchor:&ReceiptAnchor,
        event:&[u8], receipt:&OutcomeReceipt, gate:&mut dyn FnMut(&str)->Result<(),String>)
        -> Result<(GraphStep,ReceiptConsumption,Option<DispatchAttempt>),String> {
        let expected=self.receipt_from_committed(anchor,event)?;
        rc_need(*receipt==expected,"receipt conflict/owner/world")?;
        rc_need(!self.dead() && self.t()<H,"terminal life")?;
        let hm_before=self.receipt_hm_hash()?;
        let delivered=self.sim().atp>BASE;
        let (step,attempt)=self.cycle_gated(gate);
        let record=ReceiptConsumption {schema:"polaris-receipt-consumption-v1".into(),receipt:expected,
            consumer_cycle:self.t(),consumer_epoch:anchor.current_epoch,observation_delivered:delivered,
            hm_before_sha256:hm_before,hm_after_sha256:self.receipt_hm_hash()?};
        Ok((step,record,attempt))
    }
    pub(super) fn charge_service_fee(&mut self,fee:f64)->Result<(),String> {
        rc_need(fee.is_finite() && fee>=0.0 && self.atp()>fee && !self.dead(),"service affordability")?;
        let s=match &mut self.life {GenMind::Parent(p)=>&mut p.sim,GenMind::Child(c)=>&mut c.sim};
        s.atp-=fee;s.spent+=fee;
        s.out.ledger_ok=(START+s.income-s.spent-s.atp).abs()<1e-9;
        rc_need(s.out.ledger_ok,"service ledger")
    }
    pub(super) fn service_view(&self,action:String)->GraphStep {self.view(action)}
}
