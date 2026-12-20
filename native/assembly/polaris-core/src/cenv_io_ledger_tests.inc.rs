// Isolated unit fixtures only. The runner must provide a private writable test root.
// Fixtures, including deliberate corruptions, are retained for the execution manifest.
use super::*;
use std::sync::atomic::{AtomicU64,Ordering};
static NEXT:AtomicU64=AtomicU64::new(0);
fn fixture()->(PathBuf,Binding){
    let root=PathBuf::from(std::env::var_os("CENV_IO_TEST_ROOT").expect("isolated CENV_IO_TEST_ROOT required"));
    assert!(root.is_absolute() && fs::canonicalize(&root).unwrap()==root);
    let path=root.join(format!("ledger-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&path).unwrap();
    (path.join("operation"),Binding{identity:"11".repeat(32),operation:7,context_sha256:"22".repeat(32),cap_bytes:1024*1024})
}
#[test]
fn cenv_io_read_only_reopens_neither_create_a_journal_nor_spend_bytes(){
    let(path,binding)=fixture();
    for _ in 0..20{
        let ledger=Ledger::load(&path,binding.clone(),false).unwrap();
        assert_eq!(ledger.reserved(),0);assert_eq!(ledger.grants(),0);assert!(!path.exists());
    }
}
#[test]
fn cenv_io_reopens_preserve_expense_and_have_no_three_attempt_limit(){
    let(path,binding)=fixture();
    let mut ledger=Ledger::load(&path,binding.clone(),false).unwrap();
    ledger.reserve(1,1,"first write").unwrap();let first=ledger.reserved();drop(ledger);
    for _ in 0..20{
        let ledger=Ledger::load(&path,binding.clone(),true).unwrap();
        assert_eq!(ledger.reserved(),first);assert_eq!(ledger.grants(),1);
    }
    let mut ledger=Ledger::load(&path,binding.clone(),true).unwrap();
    for _ in 0..10{ledger.reserve(1,1,"small completion write").unwrap();}
    let final_reserved=ledger.reserved();drop(ledger);
    let reopened=Ledger::load(&path,binding,true).unwrap();
    assert!(final_reserved>first);assert_eq!(reopened.reserved(),final_reserved);assert_eq!(reopened.grants(),11);
}
#[test]
fn cenv_io_refusal_before_publication_writes_nothing(){
    let(path,mut binding)=fixture();binding.cap_bytes=2*JOURNAL_COST;
    let mut ledger=Ledger::load(&path,binding,false).unwrap();
    assert!(ledger.reserve(1,1,"too large for this cap").is_err());
    assert_eq!(ledger.reserved(),0);assert!(!path.exists());
}
#[test]
fn cenv_io_unpublished_partial_record_keeps_only_its_journal_charge(){
    let(path,binding)=fixture();fs::create_dir(&path).unwrap();
    let orphan=path.join("r0000000000000001.pending");fs::write(&orphan,b"{partial").unwrap();
    let mut ledger=Ledger::load(&path,binding.clone(),false).unwrap();
    assert_eq!(ledger.reserved(),2*JOURNAL_COST);assert_eq!(ledger.grants(),0);
    ledger.reserve(1,1,"first published write after orphan").unwrap();let expected=ledger.reserved();drop(ledger);
    let reopened=Ledger::load(&path,binding,true).unwrap();
    assert_eq!(reopened.reserved(),expected);assert_eq!(reopened.grants(),1);
    assert_eq!(fs::read(orphan).unwrap(),b"{partial");
}
#[test]
fn cenv_io_published_reservation_is_retained_even_without_payload_write(){
    let(path,binding)=fixture();let mut ledger=Ledger::load(&path,binding.clone(),false).unwrap();
    ledger.reserve(100_000,1,"effect never started in this fixture").unwrap();let expected=ledger.reserved();drop(ledger);
    assert_eq!(Ledger::load(&path,binding,true).unwrap().reserved(),expected);
}
#[test]
fn cenv_io_missing_required_journal_and_wrong_binding_cannot_reset_expense(){
    let(path,binding)=fixture();assert!(Ledger::load(&path,binding.clone(),true).is_err());
    let mut ledger=Ledger::load(&path,binding.clone(),false).unwrap();ledger.reserve(1,1,"write").unwrap();drop(ledger);
    let mut wrong=binding;wrong.operation+=1;
    assert!(Ledger::load(&path,wrong,true).is_err());
    assert_eq!(fs::read_dir(&path).unwrap().count(),1);
}
#[test]
fn cenv_io_corrupt_published_record_is_an_integrity_failure(){
    let(path,binding)=fixture();let mut ledger=Ledger::load(&path,binding.clone(),false).unwrap();
    ledger.reserve(1,1,"write").unwrap();drop(ledger);
    let record=fs::read_dir(&path).unwrap().next().unwrap().unwrap().path();
    let original=fs::read(&record).unwrap();fs::write(path.parent().unwrap().join("record_before_corruption.json"),original).unwrap();
    fs::write(&record,b"{}").unwrap();
    assert!(Ledger::load(&path,binding,true).is_err());assert_eq!(fs::read(record).unwrap(),b"{}");
}
