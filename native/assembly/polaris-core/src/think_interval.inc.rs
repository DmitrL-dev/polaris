// Open-perception value interval. The resident Image supplies authorization and its receipt chain.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ThinkRecord {
    pub schema: String,
    pub before_sha: String,
    pub after_sha: String,
    pub from: usize,
    pub to: usize,
    pub base_half: u32,
    pub fee_half: u32,
    pub atp_before_bits: u64,
    pub atp_after_bits: u64,
    pub spent_before_bits: u64,
    pub spent_after_bits: u64,
    pub receipt: Option<ReceiptConsumption>,
    pub hm_before_fee: Option<String>,
    pub hm_after_fee: Option<String>,
}
pub(super) enum ThinkIncoming<'a> {
    Committed(&'a ReceiptAnchor, &'a [u8], &'a OutcomeReceipt),
    Previous(&'a ThinkRecord),
}
impl GraphLife {
    pub(super) fn think_digest(&self) -> Result<String,String> {
        self.validate_checkpoint_state()?;
        Ok(Self::checkpoint_hash(&self.checkpoint_witness()?))
    }
    pub(super) fn think_seal(&self, r:&ThinkRecord) -> Result<(),String> {
        rc_need(r.schema=="scurt1-open-perception-interval-v1" && r.to==self.t()
            && r.after_sha==self.think_digest()? && r.atp_after_bits==self.atp().to_bits(),"Think seal")?;
        let p=self.receipt_signal();
        rc_need(p.harvested_bits.is_none() && p.inspected.is_none()
            && p.pending_harvest_kind.is_none() && p.pending_inspect.is_none(),"unaccounted pending after Think")
    }
    pub(super) fn think_interval(&mut self, fee_half:u32, expected:&str, incoming:ThinkIncoming<'_>)
        ->Result<ThinkRecord,String> {
        self.reject_environment_model()?; // Physical Think in CENV1 also remains explicitly on HOLD.
        self.validate_checkpoint_state()?;
        rc_need(self.think_digest()?==expected,"stale Think source")?;
        rc_need(self.supports_receipt_timing() && !self.dead(),"Think requires live HMix child")?;
        rc_need(fee_half>0 && fee_half<=400 && (self.atp()*2.0).fract()==0.0
            && self.atp()>BASE+f64::from(fee_half)/2.0,"Think fee/admission")?;
        let end=self.temporal_horizon()?;
        rc_need(self.t()<end,"Think terminal horizon")?;
        let receipt=match incoming {
            ThinkIncoming::Committed(a,e,r)=>{
                let exact=self.receipt_from_committed(a,e)?;
                rc_need(exact==*r,"Think receipt conflict")?;
                Some((a.current_epoch,exact,self.receipt_hm_hash()?))
            },
            ThinkIncoming::Previous(r)=>{self.think_seal(r)?;None},
        };
        // Work on a value copy: an error cannot partially advance the caller.
        let bytes=super::self2_work::cbor(self)?;
        let mut next:Self=super::self2_work::decode(&bytes)?;
        let (from,atp,spent)=(self.t(),self.atp(),self.sim().spent);
        next.think_inner(fee_half,end)?;
        let hm=next.receipt_hm_hash()?;
        let consumption=receipt.map(|(epoch,r,before)|ReceiptConsumption{
            schema:"polaris-receipt-consumption-v1".into(),receipt:r,consumer_cycle:next.t(),
            consumer_epoch:epoch,observation_delivered:true,hm_before_sha256:before,hm_after_sha256:hm.clone()});
        let record=ThinkRecord{schema:"scurt1-open-perception-interval-v1".into(),before_sha:expected.into(),
            after_sha:next.think_digest()?,from,to:next.t(),base_half:2,fee_half,
            atp_before_bits:atp.to_bits(),atp_after_bits:next.atp().to_bits(),
            spent_before_bits:spent.to_bits(),spent_after_bits:next.sim().spent.to_bits(),
            receipt:consumption,hm_before_fee:hm.clone(),hm_after_fee:hm};
        next.think_seal(&record)?;
        *self=next;
        Ok(record)
    }
    fn think_inner(&mut self, fee_half:u32, end:usize)->Result<(),String> {
        self.reject_environment_model()?;
        let trace=self.sim().out.trace;
        let mut context=CycleGate::ObserveOnly(end);
        let a=match &mut self.life {
            GenMind::Child(c)=>c.cycle_dispatch_timed(&mut context,true),
            _=>return Err("Think child only".into()),
        };
        rc_need(a==Some(Action::Idle),"Think interval failed")?;
        let hm=self.receipt_hm_hash()?;
        self.charge_service_fee(f64::from(fee_half)/2.0)?;
        rc_need(self.receipt_hm_hash()?==hm,"Think fee changed learning")?;
        let s=match &mut self.life {GenMind::Child(c)=>&mut c.sim,_=>unreachable!()};
        s.out.trace=mix(trace,6); // 6 is a new diagnostic Think trace code.
        self.validate_checkpoint_state()
    }
    // Data-only admission for a trusted worker's READY. Not proof of a hostile worker's computation.
    pub(super) fn verify_think_transition(&self, next:&Self, r:&ThinkRecord)->Result<(),String> {
        self.validate_checkpoint_state()?;next.think_seal(r)?;
        rc_need(r.before_sha==self.think_digest()? && r.from==self.t() && r.to==r.from+1
            && r.base_half==2 && r.fee_half>0 && r.fee_half<=400 && r.atp_before_bits==self.atp().to_bits(),"Think record identity/tariff")?;
        let fee=BASE+f64::from(r.fee_half)/2.0;
        rc_need(self.atp()>fee,"Think must retain a living successor")?;
        let b=self.sim();let a=next.sim();
        rc_need((b.atp-fee).to_bits()==a.atp.to_bits() && (b.spent+fee).to_bits()==a.spent.to_bits()
            && r.spent_before_bits==b.spent.to_bits() && r.spent_after_bits==a.spent.to_bits()
            && b.income.to_bits()==a.income.to_bits() && r.hm_before_fee==r.hm_after_fee
            && next.receipt_hm_hash()?==r.hm_after_fee,"Think ledger/fee")?;
        rc_need(b.node==a.node && b.carrying==a.carrying && b.out.moves==a.out.moves
            && b.out.harvests==a.out.harvests && b.out.inspects==a.out.inspects
            && b.out.cultivations==a.out.cultivations && a.out.trace==mix(b.out.trace,6),"Think external action")
    }
    // Fixed counterfactuals used only by the component qualification, never by the resident.
    pub(super) fn think_fixture_controls(&self)->Result<serde_json::Value,String> {
        let mut low:Self=super::self2_work::decode(&super::self2_work::cbor(self)?)?;
        if let GenMind::Child(c)=&mut low.life {let d=c.sim.atp-1.5;c.sim.atp=1.5;c.sim.spent+=d;}
        let old=super::self2_work::cbor(&low)?;
        let r=ThinkRecord{schema:"scurt1-open-perception-interval-v1".into(),before_sha:String::new(),
            after_sha:low.think_digest()?,from:low.t()-1,to:low.t(),base_half:2,fee_half:1,
            atp_before_bits:3f64.to_bits(),atp_after_bits:1.5f64.to_bits(),spent_before_bits:0,spent_after_bits:0,
            receipt:None,hm_before_fee:None,hm_after_fee:None};
        let e=low.think_interval(1,&r.after_sha,ThinkIncoming::Previous(&r)).err().ok_or("unfunded Think accepted")?;
        rc_need(super::self2_work::cbor(&low)?==old,"unfunded Think mutated")?;
        let mut season:Self=super::self2_work::decode(&super::self2_work::cbor(self)?)?;
        if let GenMind::Child(c)=&mut season.life {
            c.sim.w.fam=Family::Seasons;c.sim.w.t_switch=c.sim.t+1;c.sim.w.r=[17,19];c.sim.w.r2=[23,29];
            c.tp=c.sim.t+1;c.sim.w.tox=[true,false];
            for s in &mut c.sim.w.src {s.ready_at=c.sim.t+1;}
        }
        let before=serde_json::to_value(&season).map_err(|e|e.to_string())?;
        season.think_inner(1,season.temporal_horizon()?)?;
        let s=season.sim();
        rc_need(s.w.r==[23,29] && s.w.tox==[false,true] && s.w.src.iter().all(|x|s.t>=x.ready_at),"Think froze world time")?;
        Ok(serde_json::json!({"low_atp_rejection":e,"low_atp_unchanged":true,
            "synthetic_boundary_before":before,"synthetic_boundary_after":season,
            "season_swap_poison_swap_readiness":true,"native_calls":0}))
    }
}
