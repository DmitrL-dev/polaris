//! NRLOOK1 typed extension. No body, RNG or authority mutation lives here.
use serde::{Deserialize,Serialize};
use super::compute_units::Work;
use super::paid_perception::{Forecast,Outcome,Status,FORECAST_PASSES};

pub(super) const LOOK_PRICE_TICKS:u32=1024;
fn require(ok:bool,why:&str)->Result<(),String>{if ok{Ok(())}else{Err(why.into())}}
fn plus(a:u64,b:u64)->Result<u64,String>{a.checked_add(b).ok_or("perception counter overflow".into())}
fn cost(passes:u64,tariff:u32)->Result<f32,String>{Work{decision:passes,..Work::default()}.price(tariff)}

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Ledger {
    pub version:u8,
    pub activated_after:usize,
    pub previous_history:[u8;32],
    pub previous_body:[u8;32],
    pub look_price_ticks:u32,
    pub forecast_passes:u64,
    pub looks:u64,
    pub skips:u64,
    pub look_denials:u64,
}
impl Ledger {
    pub fn new(cycle:usize,history:[u8;32],body:[u8;32])->Self {
        Self{version:1,activated_after:cycle,previous_history:history,previous_body:body,
            look_price_ticks:LOOK_PRICE_TICKS,forecast_passes:0,looks:0,skips:0,look_denials:0}
    }
    pub fn validate(&self,cycle:usize)->Result<(),String>{
        require(self.version==1&&self.look_price_ticks==LOOK_PRICE_TICKS,"perception version/price")?;
        require(self.activated_after>0&&self.activated_after<=cycle,"perception activation cycle")?;
        let evaluated=plus(plus(self.looks,self.skips)?,self.look_denials)?;
        require(evaluated<=((cycle-self.activated_after) as u64),"perception cycle count")?;
        require(self.forecast_passes==evaluated.checked_mul(FORECAST_PASSES).ok_or("forecast overflow")?,"forecast ledger")?;
        self.look_cost()?;Ok(())
    }
    pub fn look_cost(&self)->Result<f32,String>{cost(self.looks,self.look_price_ticks)}
    pub fn forecast_cost(&self,tariff:u32)->Result<f32,String>{cost(self.forecast_passes,tariff)}
    pub fn advance(&self,event:&Event,cycle:usize)->Result<Self,String>{
        event.validate()?;
        let mut next=self.clone();
        next.forecast_passes=plus(next.forecast_passes,event.forecast_passes)?;
        match event.status {
            Some(Status::Look)=>next.looks=plus(next.looks,1)?,
            Some(Status::Skip)=>next.skips=plus(next.skips,1)?,
            Some(Status::LookDenied)=>next.look_denials=plus(next.look_denials,1)?,
            Some(Status::ComputeDenied)|None=>{},
        }
        next.validate(cycle)?;Ok(next)
    }
}

#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Event {
    pub version:u8,
    /// None: native basal step exhausted ATP, so no policy call was made.
    pub status:Option<Status>,
    pub forecast:Option<Forecast>,
    pub forecast_passes:u64,
    pub look_ticks:u64,
    pub look_price_ticks:u32,
}
impl Event {
    pub fn inactive()->Self {Self{version:1,status:None,forecast:None,forecast_passes:0,
        look_ticks:0,look_price_ticks:LOOK_PRICE_TICKS}}
    pub fn from_outcome(out:&Outcome)->Self {Self{version:1,status:Some(out.status),
        forecast:out.forecast,forecast_passes:out.forecast_passes,look_ticks:out.look_ticks,
        look_price_ticks:LOOK_PRICE_TICKS}}
    pub fn validate(&self)->Result<(),String>{
        require(self.version==1&&self.look_price_ticks==LOOK_PRICE_TICKS,"event perception version/price")?;
        let evaluated=matches!(self.status,Some(Status::Look|Status::Skip|Status::LookDenied));
        require(self.forecast_passes==if evaluated{FORECAST_PASSES}else{0},"event forecast work")?;
        require(self.look_ticks==if self.status==Some(Status::Look){u64::from(LOOK_PRICE_TICKS)}else{0},"event look charge")?;
        require(self.forecast.is_some()==evaluated,"event forecast presence")?;
        if let Some(f)=self.forecast {
            require([f.p_cue,f.gain_true,f.gain_false,f.evi,f.mean_hazard,f.value].iter().all(|x|x.is_finite())
                &&(0.0..=1.0).contains(&f.p_cue)&&f.mean_hazard>0.0,"event finite forecast")?;
            let requested=f.value>f64::from(LOOK_PRICE_TICKS)/2048.0;
            require(requested==matches!(self.status,Some(Status::Look|Status::LookDenied)),"event Look rule")?;
        }
        Ok(())
    }
    pub fn check_signal(&self,cue:Option<bool>,draw:Option<f64>,denied:bool,work:Work)->Result<(),String>{
        self.validate()?;
        let looked=self.status==Some(Status::Look);
        require(cue.is_some()==looked&&draw.is_some()==looked,"unpaid or missing cue")?;
        if let Some(d)=draw {require(d.is_finite()&&(0.0..1.0).contains(&d),"cue draw range")?;}
        require(denied==(self.status==Some(Status::ComputeDenied)),"perception compute denial")?;
        if self.status.is_none()||denied {require(work==Work::default(),"work on inactive/denied policy")?;}
        Ok(())
    }
    pub fn look_cost(&self)->Result<f32,String>{
        require(self.look_ticks<=(1<<24),"look ticks bound")?;
        Ok(self.look_ticks as f32/2048.0)
    }
    pub fn forecast_cost(&self,tariff:u32)->Result<f32,String>{cost(self.forecast_passes,tariff)}
}
