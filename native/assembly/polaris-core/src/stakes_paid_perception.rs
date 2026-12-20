//! NRLOOK1 component. The caller must place the whole logical step in its authority transaction.
//! This module grants no ownership and provides no durable commit or crash-recovery guarantee.
use super::compute_units::Work;
use super::resident_learner::{law, LearnAct, N_LAWS};
use super::resident_lfp_learner::{total, LfpController};

pub(crate) const FORECAST_PASSES: u64 = 12;
const DENOM: f64 = 2048.0;
const MAX_TICKS: u64 = 1 << 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum Status { ComputeDenied, Skip, LookDenied, Look }

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Forecast { pub p_cue: f64, pub gain_true: f64, pub gain_false: f64,
    pub evi: f64, pub mean_hazard: f64, pub value: f64 }

#[derive(Debug)]
pub(crate) struct Outcome {
    pub action: LearnAct, pub status: Status, pub forecast: Option<Forecast>,
    pub cue: Option<bool>, pub cue_draw: Option<f64>, pub work: Work,
    pub forecast_passes: u64, pub compute_ticks: u64, pub look_ticks: u64,
}

fn ticks(atp: f32) -> Result<u64, String> {
    let x = f64::from(atp) * DENOM;
    if !x.is_finite() || x < 0.0 || x > MAX_TICKS as f64 || x.fract() != 0.0 {
        return Err("ATP must be nonnegative exact 1/2048 ticks within f32 range".into());
    }
    Ok(x as u64)
}
fn price(passes: u64, tariff: u32) -> Result<u64, String> {
    let x = passes.checked_mul(u64::from(tariff)).ok_or("compute price overflow")?;
    if x > MAX_TICKS { return Err("compute price exceeds exact range".into()); }
    Ok(x)
}
fn debit(atp: &mut f32, budget: &mut u64, paid: u64) {
    assert!(*budget >= paid);
    *budget -= paid;
    *atp = (*budget as f64 / DENOM) as f32;
}
fn max_zero(x: f64) -> f64 { if 0.0 > x { 0.0 } else { x } }

fn gain_after(c: &LfpController, cue: bool) -> f64 {
    let mut b = Vec::with_capacity(N_LAWS);
    let mut pred = Vec::with_capacity(N_LAWS);
    for (i, bi) in c.b.iter().enumerate() {
        let q = law(i).2;
        let (lr, lp) = if cue { (q, 1.0-q) } else { (1.0-q, q) };
        let den = bi*lr + (1.0-bi)*lp;
        b.push(bi*lr/den); pred.push(den);
    }
    let raw: Vec<f64> = c.w.iter().zip(pred).map(|(w, p)| w*p).collect();
    let sum = total(raw.iter().copied());
    let w: Vec<f64> = raw.iter().map(|x| x/sum).collect();
    let portion = if c.reserve < 10.0 { c.reserve } else { 10.0 };
    total(w.iter().zip(b).enumerate().map(|(i,(w,b))| w*(b*law(i).0*portion+(1.0-b)*0.0*portion)))
}
/// Called only after prepayment and advancement; never reads the environment or RNG.
pub(crate) fn forecast(c: &LfpController) -> Forecast {
    let p = total(c.w.iter().zip(&c.b).enumerate()
        .map(|(i,(w,b))| w*(b*law(i).2+(1.0-b)*(1.0-law(i).2))));
    let (a,b) = (gain_after(c,true),gain_after(c,false));
    let (u1,u0) = (a-2.0,b-2.0);
    let evi = p*max_zero(u1)+(1.0-p)*max_zero(u0)-max_zero(p*u1+(1.0-p)*u0);
    let mean_hazard = total(c.w.iter().enumerate().map(|(i,w)| w*law(i).1));
    Forecast { p_cue:p, gain_true:a, gain_false:b, evi, mean_hazard,
        value:evi*(1.0/(2.0*mean_hazard)) }
}

/// Trusted source callback is invoked at most once and strictly after paying Look and cue processing.
/// A successful result is one logical step. The native caller owns commit, replay and receipt authority.
pub(crate) fn step<F: FnOnce() -> bool>(c: &mut LfpController, t: usize, atp: &mut f32,
    damaged: bool, tariff: u32, look_ticks: u32, read_regime: F) -> Result<Outcome,String> {
    step_with_reserve(c,t,atp,damaged,tariff,look_ticks,None,read_regime)
}

/// Optional resource amount is reconstructed from the owner's public resource ledger,
/// never from a hidden regime/outcome. The legacy path supplies None and is unchanged.
pub(crate) fn step_with_reserve<F: FnOnce() -> bool>(c: &mut LfpController,t:usize,atp:&mut f32,
    damaged:bool,tariff:u32,look_ticks:u32,known_reserve:Option<f64>,read_regime:F)->Result<Outcome,String>{
    step_with_income_contract(c,t,atp,damaged,tariff,look_ticks,known_reserve,IncomeContract::Unspecified,read_regime)
}

/// A model assumption, never an owner capability or a transferable action token.
/// Native adoption requires a durable, prospective policy boundary; do not switch
/// this mode when replaying a transaction started under the legacy policy.
#[derive(Clone, Copy, Debug)]
pub(crate) enum IncomeContract {
    Unspecified,
    /// The entire shared ATP pool has no external/passive recharge. Every path
    /// that can add ATP requires a Request with at least 2 ATP at dispatch
    /// (1 price + 1 retained); this floor does not decrease over time. All other
    /// transitions have nonpositive ATP delta. These claims cover ALL endpoints,
    /// not only the currently observed/damaged one. The caller must establish them.
    NresRequestOnlyV1 { mandatory_after_ticks: u64 },
}

/// Planning only: does not advance the learner, draw RNG or charge ATP.
pub(crate) fn mandatory_compute_ticks(c:&LfpController,t:usize,tariff:u32)->Result<u64,String>{
    price(c.planned_prepare_without_cue(t).passes().checked_add(FORECAST_PASSES+1)
        .ok_or("mandatory work overflow")?,tariff)
}

pub(crate) fn step_with_income_contract<F: FnOnce() -> bool>(c:&mut LfpController,t:usize,
    atp:&mut f32,damaged:bool,tariff:u32,look_ticks:u32,known_reserve:Option<f64>,
    income:IncomeContract,read_regime:F)->Result<Outcome,String>{
    if known_reserve.is_some_and(|r|!r.is_finite()||!(0.0..=100.0).contains(&r)){
        return Err("invalid public reserve".into());
    }
    let resource_floor = match income {
        IncomeContract::Unspecified => 0,
        IncomeContract::NresRequestOnlyV1 { mandatory_after_ticks } => {
            let floor=mandatory_after_ticks.checked_add(2*2048).ok_or("reserved budget overflow")?;
            if floor>MAX_TICKS{return Err("reserved budget exceeds exact range".into());}
            floor
        },
    };
    if t == 0 || t < c.cur || c.cued >= t || c.last_decision.as_ref().is_some_and(|d|d.cycle>=t) {
        return Err("stale or repeated perception cycle".into());
    }
    let mut budget = ticks(*atp)?;
    let prepare = c.planned_prepare_without_cue(t);
    let base = price(prepare.passes().checked_add(FORECAST_PASSES+1).ok_or("work overflow")?,tariff)?;
    let cue_work = Work { observation:1, weights:1, forgetting:u64::from(c.eps!=0.0), ..Work::default() };
    let extra = price(cue_work.passes(),tariff)?;
    let look = u64::from(look_ticks);
    let combined = extra.checked_add(look).ok_or("look price overflow")?;
    if combined > MAX_TICKS || base.checked_add(combined).ok_or("total overflow")? > MAX_TICKS {
        return Err("total price exceeds exact range".into());
    }
    if budget < base {
        return Ok(Outcome { action:LearnAct::Idle,status:Status::ComputeDenied,forecast:None,
            cue:None,cue_draw:None,work:Work::default(),forecast_passes:0,compute_ticks:0,look_ticks:0 });
    }
    debit(atp,&mut budget,base);
    let actual_prepare = c.prepare_without_cue(t);
    if let Some(r)=known_reserve{c.reserve=r;}
    let f = forecast(c);
    let requested = f.value > look as f64 / DENOM;
    // Reserve the global resource floor AND remaining mandatory work before dispatch.
    // The latter is a current-step budget constraint, not a proof about all futures.
    let affordable = budget.checked_sub(combined).is_some_and(|left| left >= resource_floor);
    let (status, cue, draw) = if requested && affordable {
        debit(atp,&mut budget,combined);
        let (cue,draw) = c.sense(read_regime());
        (Status::Look,Some(cue),Some(draw))
    } else { (if requested {Status::LookDenied}else{Status::Skip},None,None) };
    let (action,actual_action) = c.act_optional_metered(t,cue,*atp,damaged);
    let expected_action = Work {decision:1,..Work::default()}
        .add(if status==Status::Look {cue_work}else{Work::default()});
    assert_eq!(actual_action,expected_action);
    assert_eq!(actual_prepare,prepare);
    Ok(Outcome {action,status,forecast:Some(f),cue,cue_draw:draw,
        work:actual_prepare.add(actual_action),forecast_passes:FORECAST_PASSES,
        compute_ticks:base+if status==Status::Look {extra}else{0},
        look_ticks:if status==Status::Look {look}else{0}})
}
