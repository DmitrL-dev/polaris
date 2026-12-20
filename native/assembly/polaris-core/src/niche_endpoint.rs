//! Private executor state; deserialized data is not a live capability.
use serde::{Deserialize, Serialize};
pub(super) const PRICE: f32 = 2.0;
pub(super) const SERVICE: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Token { identity: [u8;32], epoch: u64, generation: u64 }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RepairReceipt {
    pub id: u64, pub old: u64, pub new: u64, pub paid: f32,
    pub created: u32, pub stage: Stage,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Stage { Prepared, Paid, Constructed, Activated, Declined }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cut { None, AfterPaid, AfterConstructed }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Error { Revoked, Pending, Duplicate, Healthy, Funds, Interrupted, Corrupt }
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Endpoint {
    identity: [u8;32], epoch: u64, pub generation: u64,
    pub uses: u32, pub damaged: bool, pub requests: u64,
    last_operation: u64, pending: Option<u64>,
    pub repairs: Vec<RepairReceipt>,
}
impl Endpoint {
    /// Fresh paid construction under an already established outer owner epoch.
    /// Does not restore a retired endpoint or grant an outer Lease.
    pub fn new_in_epoch(identity:[u8;32],epoch:u64)->Self {
        let mut endpoint=Self::new(identity);endpoint.epoch=epoch;endpoint
    }
    pub fn new(identity: [u8;32]) -> Self {
        Self { identity, epoch:0, generation:0, uses:0, damaged:false,
            requests:0,last_operation:0,pending:None,repairs:Vec::new() }
    }
    pub fn validate(&self, identity: [u8;32], epoch:u64) -> Result<(),Error> {
        if self.identity!=identity || self.epoch!=epoch || self.pending.is_some()
            || self.uses>SERVICE || self.damaged!=(self.uses==SERVICE) { return Err(Error::Corrupt); }
        let mut generation=0; let mut last=0;
        for r in &self.repairs {
            if r.id<=last || r.old!=generation || r.new!=generation+1 {return Err(Error::Corrupt);}
            match r.stage {
                Stage::Activated if r.paid==PRICE && r.created==1 => generation+=1,
                Stage::Declined if r.paid==0.0 && r.created==0 => (),
                _=>return Err(Error::Corrupt),
            }
            last=r.id;
        }
        if generation!=self.generation || self.requests!=generation*SERVICE as u64+self.uses as u64
            || last>self.last_operation {return Err(Error::Corrupt);}
        Ok(())
    }
    pub fn enter_epoch(&mut self, epoch:u64)->Result<(),Error> {
        if self.pending.is_some() {return Err(Error::Pending);}
        if epoch!=self.epoch+1 {return Err(Error::Corrupt);}
        self.epoch=epoch;Ok(())
    }
    pub fn token(&self)->Result<Token,Error> {
        if self.damaged {return Err(Error::Revoked);}
        Ok(Token {identity:self.identity,epoch:self.epoch,generation:self.generation})
    }
    pub fn check(&self, token:Token)->Result<(),Error> {
        if self.pending.is_some() {return Err(Error::Pending);}
        if self.token()?!=token {return Err(Error::Revoked);} Ok(())
    }
    pub fn begin_request(&mut self, token:Token, id:u64)->Result<(),Error> {
        self.check(token)?;
        if id<=self.last_operation {return Err(Error::Duplicate);}
        self.pending=Some(id);self.last_operation=id;Ok(())
    }
    pub fn finish_request(&mut self,id:u64)->Result<(),Error> {
        if self.pending!=Some(id) {return Err(Error::Pending);}
        self.requests+=1;self.uses+=1;self.damaged=self.uses==SERVICE;
        self.pending=None;Ok(())
    }
    /// Fixed local self-maintenance rule. No world label or future reward input.
    pub fn wants_repair(&self,atp:f32)->bool {self.damaged && atp>=PRICE+1.0}
    /// Same ID resumes a known in-memory stage or returns its historical result.
    /// A process restart with an incomplete outer Lease never reaches this method.
    pub fn repair(&mut self,id:u64,atp:&mut f32,cut:Cut)->Result<RepairReceipt,Error> {
        let index=if let Some(i)=self.repairs.iter().position(|r|r.id==id) {
            if self.pending.is_some() && self.pending!=Some(id) {return Err(Error::Pending);}
            if matches!(self.repairs[i].stage,Stage::Activated|Stage::Declined) {
                return Ok(self.repairs[i].clone());
            }
            i
        } else {
            if self.pending.is_some() {return Err(Error::Pending);}
            if id<=self.last_operation {return Err(Error::Duplicate);}
            if !self.damaged {return Err(Error::Healthy);}
            self.pending=Some(id);self.last_operation=id;
            self.repairs.push(RepairReceipt {id,old:self.generation,new:self.generation+1,
                paid:0.0,created:0,stage:Stage::Prepared});self.repairs.len()-1
        };
        let r=&mut self.repairs[index];
        if r.stage==Stage::Prepared {
            if !atp.is_finite() || *atp<PRICE+1.0 {
                r.stage=Stage::Declined;self.pending=None;return Ok(r.clone());
            }
            *atp-=PRICE;r.paid=PRICE;r.stage=Stage::Paid;
            if cut==Cut::AfterPaid {return Err(Error::Interrupted);}
        }
        if r.stage==Stage::Paid {
            r.created=1;r.stage=Stage::Constructed;
            if cut==Cut::AfterConstructed {return Err(Error::Interrupted);}
        }
        if r.stage!=Stage::Constructed || r.created!=1 || r.paid!=PRICE {return Err(Error::Corrupt);}
        self.generation=r.new;self.uses=0;self.damaged=false;r.stage=Stage::Activated;
        self.pending=None;Ok(r.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn worn()->(Endpoint,Token) {
        let mut e=Endpoint::new([1;32]);let t=e.token().unwrap();
        for id in 1..=4 {e.begin_request(t,id).unwrap();e.finish_request(id).unwrap();}
        (e,t)
    }
    #[test] fn wear_repair_revocation_and_duplicate() {
        let (mut e,old)=worn();let mut atp=10.0;
        assert_eq!(e.check(old),Err(Error::Revoked));
        let r=e.repair(5,&mut atp,Cut::None).unwrap();assert_eq!(r.created,1);
        assert_eq!(e.repair(5,&mut atp,Cut::None).unwrap(),r);assert_eq!(atp,8.0);
        assert_eq!(e.check(old),Err(Error::Revoked));let new=e.token().unwrap();
        e.begin_request(new,6).unwrap();e.finish_request(6).unwrap();
        assert_eq!(e.requests,5);e.validate([1;32],0).unwrap();
    }
    #[test] fn cuts_resume_once_and_block_competing() {
        for cut in [Cut::AfterPaid,Cut::AfterConstructed] {
            let(mut e,old)=worn();let mut atp=10.0;
            assert_eq!(e.repair(5,&mut atp,cut),Err(Error::Interrupted));
            assert_eq!(atp,8.0);assert_eq!(e.repair(6,&mut atp,Cut::None),Err(Error::Pending));
            assert_eq!(e.check(old),Err(Error::Pending));assert!(e.enter_epoch(1).is_err());
            e.repair(5,&mut atp,Cut::None).unwrap();assert_eq!(atp,8.0);e.validate([1;32],0).unwrap();
        }
    }
    #[test] fn pending_request_cannot_be_repaired_or_replayed() {
        let(mut e,_)=worn();let mut atp=10.0;e.repair(5,&mut atp,Cut::None).unwrap();
        let t=e.token().unwrap();e.begin_request(t,6).unwrap();
        assert_eq!(e.repair(7,&mut atp,Cut::None),Err(Error::Pending));
        assert_eq!(e.begin_request(t,6),Err(Error::Pending));assert_eq!(atp,8.0);
    }
    #[test] fn insufficient_funds_no_free_object_or_delayed_charge() {
        let(mut e,_)=worn();let mut atp=2.0;let r=e.repair(5,&mut atp,Cut::None).unwrap();
        assert_eq!(r.stage,Stage::Declined);assert_eq!(r.created,0);assert_eq!(atp,2.0);
        atp=20.0;assert_eq!(e.repair(5,&mut atp,Cut::None).unwrap(),r);assert_eq!(atp,20.0);
        assert!(e.damaged);e.validate([1;32],0).unwrap();
    }
    #[test] fn process_and_foreign_tokens_not_authority() {
        let mut e=Endpoint::new([1;32]);let old=e.token().unwrap();e.enter_epoch(1).unwrap();
        assert_eq!(e.check(old),Err(Error::Revoked));
        assert_eq!(e.check(Endpoint::new([2;32]).token().unwrap()),Err(Error::Revoked));
        assert!(e.validate([2;32],1).is_err());e.validate([1;32],1).unwrap();
    }
}
