//! Tiny opaque storage fixtures. These are not native outcome validation.
use super::*;
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
const WORLD:[u8;32]=[27;32];
const BEFORE:&[u8]=b"opaque before: paid=0; history=[old]";
const AFTER:&[u8]=b"opaque after: paid=7; history=[old,new]";
const REQUEST:&[u8]=b"opaque request for operation 41";
static CASE:AtomicU64=AtomicU64::new(0);
fn case(name:&str)->PathBuf {
 let root=PathBuf::from(std::env::var_os("POLARIS_AUTHORITY_TEST_ROOT").expect("retained fixture root")).canonicalize().unwrap();
 let results=Path::new(env!("CARGO_MANIFEST_DIR")).join("results").canonicalize().unwrap();assert!(root.starts_with(results));
 for _ in 0..100 {let p=root.join(format!("completion_{name}_{}_{}",std::process::id(),CASE.fetch_add(1,Ordering::SeqCst)));
  match fs::create_dir(&p){Ok(())=>return p,Err(e)if e.kind()==io::ErrorKind::AlreadyExists=>continue,Err(e)=>panic!("fixture {e}")}}
 panic!("fresh fixture unavailable; all previous artifacts retained")
}
fn files(root:&Path)->BTreeMap<PathBuf,Vec<u8>> {
 fn walk(base:&Path,here:&Path,out:&mut BTreeMap<PathBuf,Vec<u8>>){for e in fs::read_dir(here).unwrap(){let p=e.unwrap().path();
  if p.is_dir(){walk(base,&p,out)}else{out.insert(p.strip_prefix(base).unwrap().into(),fs::read(p).unwrap());}}}
 let mut out=BTreeMap::new();walk(root,root,&mut out);out
}
fn inventory(c:&Path,store:&Path,label:&str){
 let mut rows=String::from("relative_path\tbytes\tsha256\n");
 for(p,b)in files(store){rows.push_str(&format!("{}\t{}\t{}\n",p.display(),b.len(),hex(&hash(&b))));}
 write_new(&c.join(format!("STORE_{label}.tsv")),rows.as_bytes()).unwrap();
 write_new(&c.join(format!("HEAD_{label}")),&fs::read(store.join("HEAD")).unwrap()).unwrap();
}
fn intent(store:&Path)->(Lease,Invocation){let mut l=Lease::bootstrap(store,WORLD,BEFORE).unwrap();let i=l.begin_invocation(0,10,41,1,REQUEST).unwrap();(l,i)}
fn ready(store:&Path)->Completion{let(mut l,i)=intent(store);let r=l.prepare_completion(&i,AFTER,hash(b"result")).unwrap();
 assert!(l.is_poisoned());assert!(matches!(l.publish(10,b"forbidden"),Err(Error::Poisoned)));assert_eq!(l.head().pending_operation,Some(10));drop(l);r}
fn validate(v:CompletionValidation<'_>)->Result<(),Error>{
 if v.before_payload!=BEFORE||v.candidate_payload!=AFTER||v.invocation.request!=REQUEST||v.invocation.native_operation!=41
  ||v.invocation.transaction!=10||v.completion.result_sha256!=hash(b"result"){return Err(Error::Corrupt("opaque validator refused"));}Ok(())
}
fn rewrite(p:&Path,b:&[u8]){fs::rename(p,p.with_extension("preserved")).unwrap();write_new(p,b).unwrap();}
fn alter_marker(store:&Path,change:impl FnOnce(&mut Vec<u8>),checksum:bool){let p=store.join("completion_t10.ready");let mut b=fs::read(&p).unwrap();change(&mut b);
 if checksum{let n=b.len()-32;let h=hash(&b[..n]);b[n..].copy_from_slice(&h);}rewrite(&p,&b);}
pub(super) fn cut(point:&str){if std::env::var("POLARIS_COMPLETION_CUT").ok().as_deref()==Some(point){
 std::process::exit(match point{"payload"=>51,"marker"=>52,"history"=>53,"head"=>54,_=>panic!("unknown cut")});}}
fn child(c:&Path,store:&Path,mode:&str,wanted:i32){let args=["--exact","completion_tests::child_entry","--ignored","--nocapture"];
 write_new(&c.join(format!("{mode}.START.txt")),format!("args={args:?}\nmode={mode}\nstore={}\n",store.display()).as_bytes()).unwrap();
 let mut process=Command::new(std::env::current_exe().unwrap()).args(args).env("POLARIS_COMPLETION_CHILD",mode).env("POLARIS_COMPLETION_STORE",store)
 .stdout(Stdio::from(OpenOptions::new().write(true).create_new(true).open(c.join(format!("{mode}.stdout.log"))).unwrap()))
 .stderr(Stdio::from(OpenOptions::new().write(true).create_new(true).open(c.join(format!("{mode}.stderr.log"))).unwrap())).spawn().unwrap();
 let started=Instant::now();let status=loop{if let Some(s)=process.try_wait().unwrap(){break s;}
  if started.elapsed()>Duration::from_secs(5){process.kill().unwrap();let s=process.wait().unwrap();
   write_new(&c.join(format!("{mode}.DONE.txt")),format!("TIMEOUT\nstatus={s}\n").as_bytes()).unwrap();panic!("child timeout; fixtures retained")}
  std::thread::sleep(Duration::from_millis(10));};
 write_new(&c.join(format!("{mode}.DONE.txt")),format!("exit={:?}\nwall={:?}\n",status.code(),started.elapsed()).as_bytes()).unwrap();assert_eq!(status.code(),Some(wanted));
}
fn cut_case(mode:&str,exit:i32)->(PathBuf,PathBuf,Reconciliation){let c=case(mode);let store=c.join("store");child(&c,&store,mode,exit);
 inventory(&c,&store,"BEFORE_RECONCILE");let before=files(&store);
 let result=reconcile_completion(&store,WORLD,10,validate).unwrap();inventory(&c,&store,"AFTER_RECONCILE");
 assert_eq!(fs::read(c.join("MOCK_EFFECT.txt")).unwrap(),b"mock_effects=1; native_calls=0\n");
 for(p,b)in before{if p!=Path::new("HEAD"){assert_eq!(fs::read(store.join(p)).unwrap(),b,"existing marker/payload/history must remain exact");}}
 (c,store,result)
}

#[test]
fn ready_commits_and_exact_repeat_is_read_only_and_revalidated(){let c=case("normal");let store=c.join("store");let r=ready(&store);
 assert!(matches!(Lease::open_existing(&store,WORLD),Err(Error::Dirty{..})));
 assert_eq!(reconcile_completion(&store,WORLD,10,validate).unwrap(),Reconciliation::Committed(r));assert_eq!(read_head(&store).unwrap(),r.candidate);
 let before=files(&store);let called=std::cell::Cell::new(0);assert_eq!(reconcile_completion(&store,WORLD,10,|v|{called.set(called.get()+1);validate(v)}).unwrap(),Reconciliation::Committed(r));
 assert_eq!(called.get(),1);assert_eq!(files(&store),before);let mut l=Lease::open_existing(&store,WORLD).unwrap();assert_eq!(l.payload().unwrap(),AFTER);
}
#[test]
fn process_cut_after_payload_sync_remains_unknown_without_salvage(){let(c,store,r)=cut_case("payload",51);
 assert!(matches!(r,Reconciliation::Unknown{..}));assert_eq!(read_head(&store).unwrap().pending_operation,Some(10));
 assert!(!store.join("completion_t10.ready").exists());assert_eq!(fs::read_dir(store.join("payloads")).unwrap().count(),2);
 assert_eq!(fs::read(c.join("HEAD_BEFORE_RECONCILE")).unwrap(),fs::read(c.join("HEAD_AFTER_RECONCILE")).unwrap());
}
#[test]
fn process_cut_after_marker_sync_promotes_same_transaction(){let(_,store,r)=cut_case("marker",52);let Reconciliation::Committed(r)=r else{panic!("READY not committed")};
 assert_eq!((r.transaction,r.candidate.revision),(10,1));assert_eq!(read_head(&store).unwrap(),r.candidate);
}
#[test]
fn process_cut_after_history_sync_reuses_exact_control(){let(_,store,r)=cut_case("history",53);assert!(matches!(r,Reconciliation::Committed(_)));
 assert_eq!(read_head(&store).unwrap().pending_operation,None);assert!(store.join("history/r1_o10_p0_clean.head").exists());
}
#[test]
fn process_cut_after_head_rename_repeats_without_publication(){let(c,store,r)=cut_case("head",54);assert!(matches!(r,Reconciliation::Committed(_)));
 assert_eq!(fs::read(c.join("STORE_BEFORE_RECONCILE.tsv")).unwrap(),fs::read(c.join("STORE_AFTER_RECONCILE.tsv")).unwrap());assert_eq!(read_head(&store).unwrap().revision,1);
}
#[test]
fn missing_marker_and_wrong_transaction_never_mean_not_applied(){let c=case("missing");let s=c.join("store");ready(&s);let before=files(&s);let current=read_head(&s).unwrap();
 assert_eq!(reconcile_completion(&s,WORLD,11,|_|panic!("missing marker")).unwrap(),Reconciliation::Unknown{current});assert_eq!(files(&s),before);
 fs::rename(s.join("completion_t10.ready"),s.join("completion_t10.preserved")).unwrap();let before=files(&s);
 assert!(matches!(reconcile_completion(&s,WORLD,10,|_|panic!("no orphan salvage")).unwrap(),Reconciliation::Unknown{..}));assert_eq!(files(&s),before);
}
#[test]
fn malformed_marker_and_exact_intent_conflicts_fail_closed(){
 for mode in ["torn","checksum","length","magic","version","transaction","operation","epoch","request","before","candidate"]{
  let c=case(mode);let s=c.join("store");ready(&s);
  alter_marker(&s,|b|match mode{"torn"=>{b.pop();},"checksum"=>b[385]^=1,"length"=>b[12..16].copy_from_slice(&u32::MAX.to_le_bytes()),
   "magic"=>b[0]^=1,"version"=>b[8..12].copy_from_slice(&2u32.to_le_bytes()),"transaction"=>b[157..165].copy_from_slice(&11u64.to_le_bytes()),
   "operation"=>b[165..173].copy_from_slice(&42u64.to_le_bytes()),"epoch"=>b[173..181].copy_from_slice(&2u64.to_le_bytes()),
   "request"=>b[181]^=1,"before"=>b[125]^=1,"candidate"=>b[257]^=1,_=>unreachable!()},!matches!(mode,"torn"|"checksum"));
  let before=files(&s);assert!(reconcile_completion(&s,WORLD,10,|_|panic!("bad binding reached validator")).is_err(),"{mode}");assert_eq!(files(&s),before);
 }
}
#[test]
fn corrupt_before_candidate_or_intent_is_preserved_and_refused(){for mode in ["before","candidate","intent"]{
 let c=case(mode);let s=c.join("store");let r=ready(&s);
 let p=match mode{"before"=>s.join("payloads").join(r.before.payload_name()),"candidate"=>s.join("payloads").join(r.candidate.payload_name()),_=>s.join("invocation_t10.intent")};
 let mut b=fs::read(&p).unwrap();if mode=="intent"{b[185]^=1;let n=b.len()-32;let digest=hash(&b[..n]);b[n..].copy_from_slice(&digest);}else{b[0]^=1;}
 rewrite(&p,&b);let before=files(&s);assert!(reconcile_completion(&s,WORLD,10,|_|panic!("corrupt inputs reached validator")).is_err());assert_eq!(files(&s),before);
}}
#[test]
fn foreign_world_or_canonical_namespace_marker_is_refused(){let c=case("foreign");let a=c.join("source");let s=c.join("target");ready(&a);ready(&s);
 let before=files(&s);assert!(matches!(reconcile_completion(&s,[99;32],10,validate),Err(Error::WrongWorld)));assert_eq!(files(&s),before);
 rewrite(&s.join("completion_t10.ready"),&fs::read(a.join("completion_t10.ready")).unwrap());let before=files(&s);
 assert!(reconcile_completion(&s,WORLD,10,validate).is_err());assert_eq!(files(&s),before);
}
#[test]
fn conflicting_history_or_temporary_is_never_overwritten(){for mode in ["history","temp"]{
 let c=case(mode);let s=c.join("store");let r=ready(&s);let p=if mode=="history"{s.join("history").join(r.candidate.control_name())}else{s.join(format!("{}.tmp",r.candidate.control_name()))};
 write_new(&p,b"conflicting partial bytes").unwrap();let before=files(&s);assert!(reconcile_completion(&s,WORLD,10,validate).is_err());assert_eq!(files(&s),before);
}}
#[test]
fn validator_refusal_writes_nothing_and_repeat_still_requires_validation(){let c=case("validator");let s=c.join("store");ready(&s);let before=files(&s);
 assert!(reconcile_completion(&s,WORLD,10,|_|Err(Error::Corrupt("validator refused"))).is_err());assert_eq!(files(&s),before);
 reconcile_completion(&s,WORLD,10,validate).unwrap();let before=files(&s);
 assert!(reconcile_completion(&s,WORLD,10,|_|Err(Error::Corrupt("repeat validator refused"))).is_err());assert_eq!(files(&s),before);
}
#[test]
fn validator_mutates_candidate_is_refused_before_history_or_head_commit(){let c=case("mutating_validator");let s=c.join("store");let r=ready(&s);let old_head=fs::read(s.join("HEAD")).unwrap();
 let path=s.join("payloads").join(r.candidate.payload_name());let mut changed=AFTER.to_vec();changed[0]^=1;
 let result=reconcile_completion(&s,WORLD,10,|v|{validate(v)?;rewrite(&path,&changed);Ok(())});assert!(result.is_err());
 assert_eq!(fs::read(s.join("HEAD")).unwrap(),old_head);assert!(!s.join("history").join(r.candidate.control_name()).exists());assert_eq!(fs::read(path).unwrap(),changed);
}
#[test]
fn permanent_lock_is_retained_during_validator_and_promotion(){let c=case("lock");let s=c.join("store");let r=ready(&s);
 reconcile_completion(&s,WORLD,10,|v|{child(&c,&s,"locked",55);validate(v)}).unwrap();assert_eq!(read_head(&s).unwrap(),r.candidate);
}
#[test]
fn historical_clean_and_dirty_repeats_preserve_head_pending_and_inventory(){for mode in ["immediate_dirty","later_clean","later_dirty"]{
 let c=case(mode);let s=c.join("store");let r=ready(&s);reconcile_completion(&s,WORLD,10,validate).unwrap();
 let mut l=Lease::open_existing(&s,WORLD).unwrap();l.begin(1,20).unwrap();if mode!="immediate_dirty"{l.publish(20,b"later opaque state").unwrap();}
 if mode=="later_dirty"{l.begin(2,30).unwrap();}drop(l);let head=read_head(&s).unwrap();let before=files(&s);let called=std::cell::Cell::new(false);
 assert_eq!(reconcile_completion(&s,WORLD,10,|v|{called.set(true);validate(v)}).unwrap(),Reconciliation::Committed(r));
 assert!(called.get());assert_eq!(read_head(&s).unwrap(),head);assert_eq!(files(&s),before);
}}
#[test]
fn exact_existing_history_and_temporary_are_reused_conditionally(){let c=case("exact_controls");let s=c.join("store");let r=ready(&s);let bytes=r.candidate.encode();
 write_new(&s.join("history").join(r.candidate.control_name()),&bytes).unwrap();write_new(&s.join(format!("{}.tmp",r.candidate.control_name())),&bytes).unwrap();
 assert_eq!(reconcile_completion(&s,WORLD,10,validate).unwrap(),Reconciliation::Committed(r));assert_eq!(fs::read(s.join("HEAD")).unwrap(),bytes);
}
#[test]
fn prepare_bounds_and_wrong_live_intent_reject_before_any_write(){for mode in ["bounds","intent"]{
 let c=case(mode);let s=c.join("store");let(mut l,i)=intent(&s);let before=files(&s);
 if mode=="bounds"{assert!(matches!(l.prepare_completion(&i,&vec![0;MAX_PAYLOAD_BYTES+1],hash(b"result")),Err(Error::PayloadTooLarge)));}
 else{let mut wrong=i.clone();wrong.native_operation+=1;assert!(l.prepare_completion(&wrong,AFTER,hash(b"result")).is_err());assert!(l.is_poisoned());}
 assert_eq!(files(&s),before);assert_eq!(l.head().pending_operation,Some(10));
}}
#[test]
fn prepare_io_uncertainty_poisons_and_orphan_is_never_salvaged(){let c=case("prepare_io");let s=c.join("store");let(mut l,i)=intent(&s);
 let candidate=Head{revision:1,last_operation:10,pending_operation:None,payload_size:AFTER.len()as u64,payload_sha256:hash(AFTER),..i.before};
 let p=s.join("payloads").join(candidate.payload_name());write_new(&p,b"preserved conflicting orphan").unwrap();let before=files(&s);
 assert!(l.prepare_completion(&i,AFTER,hash(b"result")).is_err());assert!(l.is_poisoned());assert_eq!(files(&s),before);drop(l);
 assert!(matches!(reconcile_completion(&s,WORLD,10,|_|panic!("orphan admitted")).unwrap(),Reconciliation::Unknown{..}));assert_eq!(files(&s),before);
}
#[test]
fn prepare_changed_head_or_unreadable_head_poisons_without_new_writes(){for mode in ["changed","missing"]{
 let c=case(mode);let s=c.join("store");let(mut l,i)=intent(&s);fs::rename(s.join("HEAD"),s.join("HEAD.preserved")).unwrap();
 if mode=="changed"{write_new(&s.join("HEAD"),&i.before.encode()).unwrap();}let before=files(&s);
 assert!(l.prepare_completion(&i,AFTER,hash(b"result")).is_err());assert!(l.is_poisoned());assert_eq!(files(&s),before);
}}
#[test]
#[ignore="bounded subprocess cuts only; opaque storage model, not native validation"]
fn child_entry(){let mode=std::env::var("POLARIS_COMPLETION_CHILD").expect("child mode");let s=PathBuf::from(std::env::var_os("POLARIS_COMPLETION_STORE").expect("store"));
 if mode=="locked"{assert!(matches!(Lease::open_existing(&s,WORLD),Err(Error::Locked)));assert!(matches!(inspect_invocation(&s,WORLD,10),Err(Error::Locked)));std::process::exit(55);}
 std::env::set_var("POLARIS_COMPLETION_CUT",&mode);let(mut l,i)=intent(&s);
 write_new(&s.parent().unwrap().join("MOCK_EFFECT.txt"),b"mock_effects=1; native_calls=0\n").unwrap();
 l.prepare_completion(&i,AFTER,hash(b"result")).unwrap();drop(l);reconcile_completion(&s,WORLD,10,validate).unwrap();panic!("requested cut absent")
}

#[test]
fn changed_result_hash_with_valid_checksum_requires_semantic_validator_refusal(){
 let c=case("semantic_result");let s=c.join("store");ready(&s);
 // Valid structural marker/checksum and exact intent, but wrong result binding.
 alter_marker(&s,|bytes|bytes[322]^=1,true);
 let before=files(&s);let head=read_head(&s).unwrap();let called=std::cell::Cell::new(false);
 let result=reconcile_completion(&s,WORLD,10,|value|{called.set(true);validate(value)});
 assert!(called.get(),"structural checks must reach the mandatory semantic validator");
 assert!(result.is_err());assert_eq!(read_head(&s).unwrap(),head);
 assert_eq!(head.pending_operation,Some(10));assert_eq!(files(&s),before);
 assert!(!s.join("history/r1_o10_p0_clean.head").exists());
}
