//! Append-only reservations for one operation, not authority to act or a physical disk reservation.
//! Caller holds the permanent CENV I/O lock for load/reserve. No reservation is issued until
//! its record is synced and published. A leftover .pending record never authorized a data write.
use serde::{Deserialize,Serialize};
use sha2::{Digest,Sha256};
use std::collections::BTreeMap;
use std::fs::{self,File,OpenOptions};
use std::io::{Read,Write};
use std::path::{Path,PathBuf};

pub(super) const JOURNAL_COST:u64=32*1024;
const RECORD_CAP:usize=4096;
fn need(ok:bool,msg:&str)->Result<(),String>{if ok{Ok(())}else{Err(format!("CENV1 I/O: {msg}"))}}
fn hash(b:&[u8])->String{Sha256::digest(b).iter().map(|x|format!("{x:02x}")).collect()}
fn sync_dir(path:&Path)->Result<(),String>{File::open(path).and_then(|f|f.sync_all()).map_err(|e|e.to_string())}
fn read_record(path:&Path)->Result<Vec<u8>,String>{
    let meta=fs::symlink_metadata(path).map_err(|e|e.to_string())?;
    need(meta.is_file() && !meta.file_type().is_symlink() && meta.len()<=RECORD_CAP as u64,"record type/size")?;
    let mut out=Vec::new();File::open(path).map_err(|e|e.to_string())?.take(RECORD_CAP as u64+1)
        .read_to_end(&mut out).map_err(|e|e.to_string())?;
    need(out.len()<=RECORD_CAP,"record grew")?;Ok(out)
}
fn data_tariff(bytes:u64,files:u64)->Result<u64,String>{
    need(files>0 && files<=256,"write group file bound")?;
    let data=bytes.checked_add(4095).ok_or("I/O byte overflow")?/4096*4096;
    data.checked_add(files.checked_mul(8192).ok_or("I/O metadata overflow")?).ok_or("I/O tariff overflow".into())
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Binding {
    pub identity:String,pub operation:u64,pub context_sha256:String,pub cap_bytes:u64,
}
impl Binding {
    fn validate(&self)->Result<(),String>{
        let hex=|s:&str|s.len()==64 && s.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        need(hex(&self.identity) && hex(&self.context_sha256) && self.operation>0
            && self.cap_bytes>=JOURNAL_COST*2 && self.cap_bytes<=1024*1024*1024,"binding/cap")
    }
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Charge {
    schema:String,binding:Binding,sequence:u64,reserved_before:u64,reserved_after:u64,
    data_bytes:u64,data_files:u64,write_scope:String,unix_time_ns:String,
}
pub(super) struct Ledger {
    dir:PathBuf,binding:Binding,reserved:u64,next_sequence:u64,grants:u64,exists:bool,poisoned:bool,
}
impl Ledger {
    // require_existing is used for recovery: a missing journal must never reset old expenses.
    pub(super) fn load(dir:&Path,binding:Binding,require_existing:bool)->Result<Self,String>{
        binding.validate()?;
        let meta=match fs::symlink_metadata(dir){
            Ok(m)=>Some(m),Err(e) if e.kind()==std::io::ErrorKind::NotFound=>None,
            Err(e)=>return Err(e.to_string()),
        };
        if meta.is_none(){
            need(!require_existing,"missing operation journal; preserve pending")?;
            return Ok(Self{dir:dir.to_path_buf(),binding,reserved:0,next_sequence:1,grants:0,exists:false,poisoned:false});
        }
        let meta=meta.ok_or("journal metadata")?;
        need(meta.is_dir() && !meta.file_type().is_symlink() && fs::canonicalize(dir).map_err(|e|e.to_string())?==dir,
            "canonical journal directory")?;
        let mut ordered=BTreeMap::new();
        for item in fs::read_dir(dir).map_err(|e|e.to_string())?{
            let entry=item.map_err(|e|e.to_string())?;
            let name=entry.file_name().into_string().map_err(|_|"journal filename UTF8")?;
            let parts:Vec<_>=name.split('.').collect();
            need(parts.len()==2 || parts.len()==3,"journal filename")?;
            let number=parts[0].strip_prefix('r').ok_or("journal record prefix")?;
            need(number.len()==16 && number.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b)),"record sequence syntax")?;
            let seq=u64::from_str_radix(number,16).map_err(|e|e.to_string())?;
            let checksum=if parts.len()==2{
                need(parts[1]=="pending","unknown journal suffix")?;None
            }else{
                need(parts[2]=="json" && parts[1].len()==64
                    && parts[1].bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b)),"record hash syntax")?;
                Some(parts[1].to_string())
            };
            need(seq>0 && ordered.insert(seq,(entry.path(),checksum)).is_none(),"duplicate journal sequence")?;
            need(ordered.len() as u64<=binding.cap_bytes/JOURNAL_COST,"journal entry bound")?;
        }
        // Directory existence retains its bootstrap charge even if creation was interrupted.
        let mut reserved=JOURNAL_COST;let mut next=1u64;let mut grants=0u64;
        for (seq,(path,checksum)) in ordered{
            need(seq==next,"journal sequence gap")?;next=next.checked_add(1).ok_or("I/O sequence overflow")?;
            let bytes=read_record(&path)?;
            if let Some(checksum)=checksum{
                need(hash(&bytes)==checksum,"journal record digest")?;
                let r:Charge=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                let cost=data_tariff(r.data_bytes,r.data_files)?.checked_add(JOURNAL_COST).ok_or("I/O charge overflow")?;
                need(r.schema=="cenv1-io-charge-v2" && r.binding==binding && r.sequence==seq
                    && r.reserved_before==reserved && reserved.checked_add(cost)==Some(r.reserved_after)
                    && !r.write_scope.is_empty() && r.write_scope.len()<=1024
                    && !r.unix_time_ns.is_empty() && r.unix_time_ns.bytes().all(|b|b.is_ascii_digit()),"journal binding/totals")?;
                need(serde_json::to_vec(&r).map_err(|e|e.to_string())?==bytes,"canonical journal record")?;
                reserved=r.reserved_after;grants+=1;
            }else{
                // No payload write could follow an unpublished grant. Keep the orphan and its
                // bounded journal cost; never promote it or charge a full fictitious retry.
                reserved=reserved.checked_add(JOURNAL_COST).ok_or("I/O orphan overflow")?;
            }
            need(reserved<=binding.cap_bytes,"accumulated reservation exceeds cap")?;
        }
        need(!require_existing || grants>0,"recovery journal has no published grant")?;
        Ok(Self{dir:dir.to_path_buf(),binding,reserved,next_sequence:next,grants,exists:true,poisoned:false})
    }
    pub(super) fn reserved(&self)->u64{self.reserved}
    #[cfg(test)]
    pub(super) fn grants(&self)->u64{self.grants}
    pub(super) fn additional(&self,bytes:u64,files:u64)->Result<u64,String>{
        need(!self.poisoned,"failed publication requires reload")?;
        let bootstrap=if self.exists{0}else{JOURNAL_COST};
        let amount=data_tariff(bytes,files)?.checked_add(JOURNAL_COST).and_then(|x|x.checked_add(bootstrap))
            .ok_or("I/O reservation overflow")?;
        let after=self.reserved.checked_add(amount).ok_or("I/O total overflow")?;
        need(after<=self.binding.cap_bytes,"operation byte budget exhausted; preserve result")?;
        Ok(amount)
    }
    pub(super) fn reserve(&mut self,bytes:u64,files:u64,scope:&str)->Result<(),String>{
        let amount=self.additional(bytes,files)?;
        need(!scope.is_empty() && scope.len()<=1024,"write scope")?;
        let now=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e|e.to_string())?.as_nanos();
        let before=self.reserved+if self.exists{0}else{JOURNAL_COST};
        let after=self.reserved.checked_add(amount).ok_or("I/O total overflow")?;
        let record=Charge{schema:"cenv1-io-charge-v2".into(),binding:self.binding.clone(),sequence:self.next_sequence,
            reserved_before:before,reserved_after:after,data_bytes:bytes,data_files:files,
            write_scope:scope.into(),unix_time_ns:now.to_string()};
        let raw=serde_json::to_vec(&record).map_err(|e|e.to_string())?;
        need(raw.len()<=RECORD_CAP,"record serialization cap")?;
        self.poisoned=true;
        if !self.exists{
            fs::create_dir(&self.dir).map_err(|e|e.to_string())?;
            sync_dir(self.dir.parent().ok_or("journal parent")?)?;self.exists=true;
        }
        let tmp=self.dir.join(format!("r{:016x}.pending",self.next_sequence));
        let final_path=self.dir.join(format!("r{:016x}.{}.json",self.next_sequence,hash(&raw)));
        need(fs::symlink_metadata(&final_path).is_err_and(|e|e.kind()==std::io::ErrorKind::NotFound),"journal target already exists/unreadable")?;
        let mut f=OpenOptions::new().create_new(true).write(true).open(&tmp).map_err(|e|e.to_string())?;
        f.write_all(&raw).and_then(|_|f.sync_all()).map_err(|e|e.to_string())?;drop(f);
        fs::rename(&tmp,&final_path).map_err(|e|e.to_string())?;sync_dir(&self.dir)?;
        self.reserved=after;self.next_sequence=self.next_sequence.checked_add(1).ok_or("I/O sequence overflow")?;
        self.grants+=1;self.poisoned=false;Ok(())
    }
}

#[cfg(test)]
#[path="cenv_io_ledger_tests.inc.rs"]
mod tests;
