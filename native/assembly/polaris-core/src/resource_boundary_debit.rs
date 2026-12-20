//! Private in-memory repair accounting. Serialized snapshots confer no rights.
use super::{Controller, Error, Metabolism, Need, ticks};
use super::mechanics::TICKS_PER_ENERGY;
use super::resource_session::paid_endpoint::RepairAuthorization;
use serde::Serialize;
const PRICE: u64 = 2 * TICKS_PER_ENERGY;
const LIMIT: usize = 8;

#[derive(Debug, Serialize)]
#[cfg_attr(feature="native-resource-restart-v1",derive(Clone,serde::Deserialize))]
#[serde(deny_unknown_fields)]
pub(super) struct Ledger {
    owner_key: String, world: [u8;32], custody: u64, epoch: u64,
    initial_cycle: usize, initial_atp_bits: u32, entries: Vec<Debit>,
}
#[derive(Debug, Serialize)]
#[cfg_attr(feature="native-resource-restart-v1",derive(Clone,serde::Deserialize))]
#[serde(deny_unknown_fields)]
struct Debit {
    repair_id: u64, revision: u64, cycle: usize,
    old_generation: u64, new_generation: u64,
    before_bits: u32, after_bits: u32, price_ticks: u64,
}

#[cfg(feature="native-resource-restart-v1")]
#[derive(Clone,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PaidRepairData {
    pub id:u64,pub old:u64,pub new:u64,pub paid_ticks:u64,
}

#[cfg(feature="native-resource-restart-v1")]
impl Ledger {
    pub(super) fn paid_revision(&self,id:u64)->Option<u64> {
        self.entries.iter().find(|e|e.repair_id==id).map(|e|e.revision)
    }
    pub(super) fn reserve_resume_capacity(&mut self)->Result<(),Error> {
        if self.entries.len()>LIMIT {return Err(Error::Capacity);}
        self.entries.try_reserve_exact(LIMIT-self.entries.len()).map_err(|_|Error::Allocation)
    }
    /// The input boundary before row `revision`, including every repair after
    /// the preceding resource row. Call only after complete ledger validation.
    pub(super) fn input_atp_bits(&self,revision:usize,rows:&[super::Row])->Result<u32,Error> {
        if revision>rows.len() {return Err(Error::Mismatch);}
        let mut bits=if revision==0 {self.initial_atp_bits} else {rows[revision-1].actual.atp_after_bits};
        for e in &self.entries {
            if e.revision==revision as u64 {bits=e.after_bits;}
        }
        Ok(bits)
    }
    /// Plain private data validation. This does not construct payment authority.
    pub(super) fn validate_restart(&self,owner:&str,world:[u8;32],custody:u64,epoch:u64,
        activated_cycle:usize,rows:&[super::Row],paid_repairs:&[PaidRepairData])->Result<u32,Error> {
        if self.owner_key!=owner || self.world!=world || self.custody!=custody
            || custody==0 || self.epoch!=epoch || epoch==0
            || self.initial_cycle!=activated_cycle || self.entries.len()>LIMIT
            || self.entries.len()!=paid_repairs.len() {
            return Err(Error::OwnerMismatch);
        }
        ticks(f32::from_bits(self.initial_atp_bits))?;
        let mut previous_revision=None;
        let mut previous_after=self.initial_atp_bits;
        let mut generation=0;
        let mut current=rows.last().map(|r|r.actual.atp_after_bits).unwrap_or(self.initial_atp_bits);
        for (i,e) in self.entries.iter().enumerate() {
            // Witnesses are copied from the separate repair journal, never
            // derived from this debit ledger. Full import also binds that journal.
            let paid=&paid_repairs[i];
            if (e.repair_id,e.old_generation,e.new_generation,e.price_ticks)
                !=(paid.id,paid.old,paid.new,paid.paid_ticks) {return Err(Error::Mismatch);}
            let (base,cycle)=if e.revision==0 {(self.initial_atp_bits,self.initial_cycle)} else {
                let r=rows.get(usize::try_from(e.revision-1).map_err(|_|Error::Mismatch)?)
                    .ok_or(Error::Mismatch)?;
                if r.actual.revision_after!=e.revision {return Err(Error::Mismatch);}
                (r.actual.atp_after_bits,r.actual.cycle)
            };
            if previous_revision.is_some_and(|r|r>e.revision)
                || e.revision>rows.len() as u64 || e.cycle!=cycle
                || e.old_generation!=generation || e.old_generation.checked_add(1)!=Some(e.new_generation)
                || e.price_ticks!=PRICE || self.entries[..i].iter().any(|x|x.repair_id==e.repair_id) {
                return Err(Error::Mismatch);
            }
            let expected=if previous_revision==Some(e.revision) {previous_after} else {base};
            if expected!=e.before_bits || ticks(f32::from_bits(e.before_bits))?
                .checked_sub(ticks(f32::from_bits(e.after_bits))?)!=Some(PRICE) {
                return Err(Error::Mismatch);
            }
            previous_revision=Some(e.revision);previous_after=e.after_bits;generation=e.new_generation;
            if e.revision==rows.len() as u64 {current=e.after_bits;}
        }
        Ok(current)
    }
}

impl Controller {
    /// Initial private binding only. This does not authorize any payment.
    pub(super) fn bind_repair_boundary(&mut self, m: &Metabolism,
        world: [u8;32], custody: u64, epoch: u64) -> Result<(), Error> {
        if self.boundary_debits.is_some() || !self.rows.is_empty()
            || self.pending.is_some() || self.aif_step.is_some() || self.retired
            || self.world.poison().is_some() || self.world.revision()!=0
            || self.activated_cycle!=m.cycle || self.last_choice_cycle!=m.cycle
            || custody==0 || epoch==0 { return Err(Error::IncompatibleCheckpoint); }
        Need::observe(m)?;
        let mut entries=Vec::new();
        entries.try_reserve_exact(LIMIT).map_err(|_|Error::Allocation)?;
        self.boundary_debits=Some(Ledger {owner_key:self.owner_key.clone(),world,custody,epoch,
            initial_cycle:m.cycle,initial_atp_bits:m.atp.to_bits(),entries});
        Ok(())
    }

    /// Old revision debits remain evidence but are never subtracted from a new row.
    pub(super) fn repair_boundary_atp(&self) -> Result<Option<u32>, Error> {
        let Some(book)=&self.boundary_debits else { return Ok(None); };
        if book.owner_key!=self.owner_key || book.initial_cycle!=self.activated_cycle
            || book.entries.len()>LIMIT { return Err(Error::OwnerMismatch); }
        let mut previous_revision=None;
        let mut previous_after=book.initial_atp_bits;
        let mut current=self.rows.last().map(|r|r.actual.atp_after_bits).unwrap_or(book.initial_atp_bits);
        for (i,e) in book.entries.iter().enumerate() {
            let (base,cycle)=if e.revision==0 {(book.initial_atp_bits,book.initial_cycle)} else {
                let row=self.rows.get(usize::try_from(e.revision-1).map_err(|_|Error::Mismatch)?)
                    .ok_or(Error::Mismatch)?;
                if row.actual.revision_after!=e.revision { return Err(Error::Mismatch); }
                (row.actual.atp_after_bits,row.actual.cycle)
            };
            if previous_revision.is_some_and(|r|r>e.revision) || e.revision>self.world.revision()
                || e.cycle!=cycle || e.old_generation.checked_add(1)!=Some(e.new_generation)
                || e.price_ticks!=PRICE || book.entries[..i].iter().any(|old|old.repair_id==e.repair_id) {
                return Err(Error::Mismatch);
            }
            let expected=if previous_revision==Some(e.revision) {previous_after} else {base};
            if expected!=e.before_bits || ticks(f32::from_bits(e.before_bits))?
                .checked_sub(ticks(f32::from_bits(e.after_bits))?)!=Some(PRICE) {
                return Err(Error::Mismatch);
            }
            previous_revision=Some(e.revision); previous_after=e.after_bits;
            if e.revision==self.world.revision() {current=e.after_bits;}
        }
        Ok(Some(current))
    }

    /// Only the private checked endpoint path constructs this consumed capability.
    pub(super) fn pay_repair_boundary(&mut self,m:&mut Metabolism,
        authorization:RepairAuthorization)->Result<(),Error> {
        super::resource_percept::observe_component(self,m)?;
        let (owner,world,custody,epoch,id,old,new)=authorization.into_parts();
        let book=self.boundary_debits.as_ref().ok_or(Error::OwnerMismatch)?;
        if book.owner_key!=owner || book.world!=world || book.custody!=custody || book.epoch!=epoch {
            return Err(Error::OwnerMismatch);
        }
        if old.checked_add(1)!=Some(new) || book.entries.iter().any(|e|e.repair_id==id) {
            return Err(Error::Mismatch);
        }
        if book.entries.len()==LIMIT || book.entries.capacity()<=book.entries.len() {return Err(Error::Capacity);}
        let before_bits=m.atp.to_bits(); let before=ticks(m.atp)?; let after=m.atp-2.0;
        if before.checked_sub(ticks(after)?)!=Some(PRICE) {return Err(Error::Energy);}
        let revision=self.world.revision(); let cycle=m.cycle;
        self.retired=true;
        m.drain(2.0);
        // Reserved capacity; no allocation, callback, RNG or fallible conversion
        // between the real debit and storage of its actual readback.
        self.boundary_debits.as_mut().unwrap().entries.push(Debit {repair_id:id,revision,cycle,
            old_generation:old,new_generation:new,before_bits,after_bits:m.atp.to_bits(),price_ticks:PRICE});
        if m.atp.to_bits()!=after.to_bits() {return Err(Error::Mismatch);}
        self.retired=false;
        Ok(())
    }
    pub(super) fn boundary_payment_recorded(&self,id:u64)->bool {
        self.boundary_debits.as_ref().is_some_and(|b|b.entries.iter().any(|e|e.repair_id==id))
    }
    pub(super) fn boundary_paid_ticks(&self)->u64 {
        self.boundary_debits.as_ref().map(|b|b.entries.iter().map(|e|e.price_ticks).sum()).unwrap_or(0)
    }
}

/// Temporary data corruption only, restored exactly. Never replay an operation.
fn corruption(c:&Controller,m:&Metabolism,label:&str)->serde_json::Value {
    let error=super::resource_percept::observe_component(c,m).unwrap_err();
    serde_json::json!({"case":label,"boundary_debits":c.boundary_debits,
        "percept":{"error":format!("{error:?}")},"error":format!("{error:?}")})
}
pub(super) fn qualify_bad_journal(c:&mut Controller,m:&Metabolism)->serde_json::Value {
    use serde_json::json;
    let original=serde_json::to_value(&c.boundary_debits).unwrap(); let mut results=Vec::new();
    let name=c.boundary_debits.as_ref().unwrap().owner_key.clone();
    c.boundary_debits.as_mut().unwrap().owner_key.push_str("/wrong-owner");
    results.push(corruption(c,m,"foreign_owner"));
    c.boundary_debits.as_mut().unwrap().owner_key=name;
    let revision=c.boundary_debits.as_ref().unwrap().entries[0].revision;
    c.boundary_debits.as_mut().unwrap().entries[0].revision=0;
    results.push(corruption(c,m,"stale_revision"));
    c.boundary_debits.as_mut().unwrap().entries[0].revision=revision;
    let before=c.boundary_debits.as_ref().unwrap().entries[0].before_bits;
    c.boundary_debits.as_mut().unwrap().entries[0].before_bits^=1;
    results.push(corruption(c,m,"wrong_debit_before"));
    c.boundary_debits.as_mut().unwrap().entries[0].before_bits=before;
    let b=c.boundary_debits.as_mut().unwrap(); let e=&b.entries[0];
    let duplicate=Debit {repair_id:e.repair_id,revision:e.revision,cycle:e.cycle,
        old_generation:e.old_generation,new_generation:e.new_generation,before_bits:e.before_bits,
        after_bits:e.after_bits,price_ticks:e.price_ticks};
    b.entries.push(duplicate);
    results.push(corruption(c,m,"duplicate_debit"));
    c.boundary_debits.as_mut().unwrap().entries.pop();
    assert_eq!(serde_json::to_value(&c.boundary_debits).unwrap(),original);
    json!({"mode":"private-data corruption, no real operation","results":results,"restored_exactly":true,
        "before":original,"after":c.boundary_debits})
}
