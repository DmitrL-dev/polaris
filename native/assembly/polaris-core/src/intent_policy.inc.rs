pub(super) const TIMED_PROFILE:&str="nhtnative1-receipt-before-predict-v1";
#[derive(Clone,Copy,Debug)]
pub(super) struct ExecutorView { pub uses:u32 }
#[derive(Clone,Copy,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
pub(super) enum IntentKind { Request, Maintain }
#[derive(Clone,Debug,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct IntentProposal {
    pub kind:IntentKind,pub action:String,pub target:Option<usize>,
    pub quote:Option<super::budget::Quote>,pub reason:String,
}
#[derive(Debug,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct IntentAttempt {pub proposal:IntentProposal,pub admitted:bool,pub error:Option<String>}
struct Chosen {action:Action,request:bool}
enum CycleGate<'a> {
    ObserveOnly(usize),
    #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
    Forecast(ExecutorView, usize, &'a mut motor_inquiry::Memory, &'a mut dyn FnMut(&IntentProposal)->Result<(),String>),
    Legacy(&'a mut dyn FnMut(Action)->Result<(),String>),
    Intent(ExecutorView,usize,&'a mut dyn FnMut(&IntentProposal)->Result<(),String>),
}
impl CycleGate<'_> {
    fn valuation_end(&self)->usize {
        match self {
            Self::Legacy(_)=>H,
            Self::Intent(_,end,_)|Self::ObserveOnly(end)=>*end,
            #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
            Self::Forecast(_,end,_,_)=>*end,
        }
    }
    fn choose(&mut self,ag:&mut Agent,o:&Obs)->Result<Chosen,String> {
        match self {
            Self::ObserveOnly(_)=>{ag.observe(o);Ok(Chosen{action:Action::Idle,request:false})},
            Self::Legacy(gate)=>ag.propose(o).admit(*gate).map(|action|Chosen{action,request:true}),
            #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
            Self::Forecast(view,end,memory,gate) => {
                memory.begin_tick();
                let access = motor_inquiry::Access::forecast(o.t, view.uses < super::port::SERVICE);
                memory.choose(ag,o,*view,*end,access,*gate)
            }
            Self::Intent(view,end,gate)=>{
                let draft=ag.propose_intent(o,*view,*end);
                let proposal=draft.intent.as_ref().expect("intent draft");
                let request=proposal.kind==IntentKind::Request;
                gate(proposal)?;
                draft.admit(&mut |_|Ok(())).map(|action|Chosen{action,request})
            }
        }
    }
}
pub(super) fn quote_after_base(t:usize,atp:f64,view:ExecutorView,d:usize,ready:f64)->Option<super::budget::Quote> {
    quote_after_base_until(t,atp,view,d,ready,H)
}
fn quote_after_base_until(t:usize,atp:f64,view:ExecutorView,d:usize,ready:f64,end:usize)->Option<super::budget::Quote> {
    if t==0 || t>end || !atp.is_finite() || atp<=0.0 || !ready.is_finite() || ready<0.0 || ready>u32::MAX as f64 {return None;}
    let before=(atp+BASE)*2.0;
    if before.fract()!=0.0 || before>CAP*2.0 {return None;}
    super::budget::route_quote_until(u32::try_from(end).ok()?,u32::try_from(t-1).ok()?,before as u32,view.uses,u32::try_from(d).ok()?,ready.ceil() as u32).ok()
}
fn quote_observed(o:&Obs,view:ExecutorView,d:usize,ready:f64)->Option<super::budget::Quote> {quote_after_base(o.t,o.atp,view,d,ready)}
fn quote_observed_until(o:&Obs,view:ExecutorView,d:usize,ready:f64,end:usize)->Option<super::budget::Quote> {quote_after_base_until(o.t,o.atp,view,d,ready,end)}
fn priced_score(o:&Obs,view:ExecutorView,d:usize,ready:f64,value:f64,extra:f64,end:usize)->Option<f64> {
    let q=quote_observed_until(o,view,d,ready,end)?;
    let cost=q.total_cost_half_before_income as f64/2.0+extra;
    if !q.within_horizon || o.atp+BASE<=cost {return None;}
    Some((value-cost)/q.elapsed_ticks as f64)
}
impl Agent {
    fn quote_target(&self,o:&Obs,view:ExecutorView,v:usize,end:usize)->Option<super::budget::Quote> {
        let k=self.srcs.get(v)?.as_ref()?;
        let ready=if v==o.node && o.src.is_some_and(|(_,r)|r) {o.t as f64}
            else {match (k.harvested,k.unready_seen) {
                (Some(h),_)=>h as f64+if k.cult_h{(self.r_hat(k.kind)/2.0).ceil()}else{self.r_hat(k.kind)},
                (None,Some(s))=>s as f64+self.r_hat(k.kind)/2.0,
                (None,None)=>0.0,
            }};
        let(d,_)=self.bfs(o.node,&self.adj);quote_observed_until(o,view,*d.get(v)?,ready,end)
    }
    fn propose_intent(&mut self,o:&Obs,view:ExecutorView,end:usize)->DecisionDraft<'_> {
        self.observe(o);
        let mut action=self.choose_observed_until(o,Some(view),end);
        let quote=self.target.and_then(|v|self.quote_target(o,view,v,end));
        let cost=match action{Action::Move(_)=>MOVE,Action::Inspect=>INSPECT,Action::Repair=>REPAIR,Action::Cultivate=>CULT,_=>0.0};
        let before=o.atp+BASE;
        let extra=if view.uses==4 {BASE+super::port::PRICE as f64}else{0.0};
        let prefix_funded=before>BASE+cost+extra && o.t+usize::from(view.uses==4)<=end;
        let mut kind=IntentKind::Request;let mut reason="PRICED_CHOICE";
        if view.uses==4 {
            if (action!=Action::Idle && prefix_funded) || (action==Action::Idle && quote.as_ref().is_some_and(|q|q.funded)) {
                kind=IntentKind::Maintain;action=Action::Idle;reason="SERVICE_FOR_SELECTED_PLAN_OR_REQUEST";
            }else{action=Action::Idle;reason="NO_FUNDED_SERVICE_PURPOSE";}
        }else if action!=Action::Idle && !prefix_funded {action=Action::Idle;reason="UNFUNDED_NEXT_REQUEST";}
        let proposal=IntentProposal{kind,action:format!("{action:?}"),target:self.target,quote,reason:reason.into()};
        DecisionDraft{agent:self,action,node:o.node,tick:o.t,kind:o.src.map(|s|s.0),intent:Some(proposal)}
    }
}
impl GraphLife {
    pub(super) fn supports_receipt_timing(&self)->bool {matches!(&self.life,GenMind::Child(_))}
    pub(super) fn cycle_intent(&mut self,view:ExecutorView,gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>)
        ->(GraphStep,Option<IntentAttempt>) {
        self.cycle_intent_timed(view,gate,false)
    }
    pub(super) fn cycle_intent_timed(&mut self,view:ExecutorView,gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>,receipt_first:bool)
        ->(GraphStep,Option<IntentAttempt>) {
        assert!(self.clock_v1.is_none(),"continued graph requires explicit context");
        self.cycle_intent_until(view,gate,receipt_first,H)
    }
    fn cycle_intent_until(&mut self,view:ExecutorView,gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>,receipt_first:bool,end:usize)
        ->(GraphStep,Option<IntentAttempt>) {
        assert!(self.environment_v1.is_none(),"CENV1 requires physical context");
        self.cycle_intent_environment(view,gate,receipt_first,end).expect("infallible legacy environment")
    }
    fn cycle_intent_environment(&mut self,view:ExecutorView,gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>,receipt_first:bool,end:usize)
        ->Result<(GraphStep,Option<IntentAttempt>),String> {
        let mut attempt=None;
        let mut record=|p:&IntentProposal| {
            assert!(attempt.is_none());let r=gate(p);
            attempt=Some(IntentAttempt{proposal:p.clone(),admitted:r.is_ok(),error:r.as_ref().err().cloned()});r
        };
        #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
        let mut context = match self.forecast_memory.as_deref_mut() {
            Some(memory) => CycleGate::Forecast(view,end,memory,&mut record),
            None => CycleGate::Intent(view,end,&mut record),
        };
        #[cfg(not(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1"))))]
        let mut context=CycleGate::Intent(view,end,&mut record);
        let performed=match (&mut self.life,&mut self.environment_v1) {
            (GenMind::Parent(p),None)=>p.cycle_dispatch(&mut context),
            (GenMind::Parent(_),Some(_))=>return Err("CENV1: parent profile unsupported".into()),
            (GenMind::Child(c),environment)=>c.cycle_dispatch_environment(&mut context,receipt_first,environment.as_mut())?,
        };
        Ok((self.view(performed.map_or_else(||"DeadAtBase".into(),|a|format!("{a:?}"))),attempt))
    }
    pub(super) fn cycle_receipt_intent(&mut self,anchor:&ReceiptAnchor,event:&[u8],receipt:&OutcomeReceipt,
        view:ExecutorView,gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>)
        ->Result<(GraphStep,ReceiptConsumption,Option<IntentAttempt>),String> {
        self.cycle_receipt_intent_timed(anchor,event,receipt,view,gate,false)
    }
    pub(super) fn cycle_receipt_intent_timed(&mut self,anchor:&ReceiptAnchor,event:&[u8],receipt:&OutcomeReceipt,
        view:ExecutorView,gate:&mut dyn FnMut(&IntentProposal)->Result<(),String>,receipt_first:bool)
        ->Result<(GraphStep,ReceiptConsumption,Option<IntentAttempt>),String> {
        let expected=self.receipt_from_committed(anchor,event)?;
        rc_need(*receipt==expected,"receipt conflict/owner/world")?;
        rc_need(!self.dead() && self.t()<H,"terminal life")?;
        let hm_before=self.receipt_hm_hash()?;let delivered=self.atp()>BASE;
        let(step,attempt)=self.cycle_intent_timed(view,gate,receipt_first);
        Ok((step,ReceiptConsumption{schema:"polaris-receipt-consumption-v1".into(),receipt:expected,
            consumer_cycle:self.t(),consumer_epoch:anchor.current_epoch,observation_delivered:delivered,
            hm_before_sha256:hm_before,hm_after_sha256:self.receipt_hm_hash()?},attempt))
    }
}
