use super::*;
use std::path::PathBuf;
use std::process::Command;
#[path = "stakes_chunk_store_legacy_test.rs"]
mod legacy;

fn root(label: &str) -> PathBuf {
    let p = PathBuf::from(std::env::var_os("NSTORE_TEST_OUTPUT").expect("explicit isolated output required")).join(label);
    fs::create_dir(&p).unwrap();
    for d in ["chunks", "manifests", "tmp"] { fs::create_dir(p.join(d)).unwrap(); }
    p
}
fn bytes(n: usize) -> Vec<u8> {
    let mut s = 0x4e53544f52453031u64;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s as u8 }).collect()
}
fn packed_path(root: &Path, data: &[u8]) -> PathBuf { root.join(PACKED_DIR).join(hex(&Sha256::digest(data))) }
fn fixture(label: &str) -> (PathBuf,Vec<u8>,[u8;32]) {
    let p = root(label); let b = vec![7; MIN]; let (h,_,_) = store(&p,&b).unwrap(); (p,b,h)
}
pub(super) fn crash_point(path: &Path, phase: &str) {
    let kind = if path.parent().unwrap().ends_with("manifests") { "manifest" } else { "chunk" };
    if std::env::var("NSTORE_TEST_CRASH").ok().as_deref() == Some(&format!("{kind}_{phase}")) { std::process::abort(); }
}

#[test] fn compressed_roundtrip_and_dedup() {
    let (p,b,h)=fixture("roundtrip"); assert_eq!(load(&p,h,b.len()).unwrap(),b);
    let packed=fs::read(packed_path(&p,&b)).unwrap(); assert!(packed.len()<b.len()/4);
    assert_eq!(store(&p,&b).unwrap(),(h,0,0));
}
#[test] fn incompressible_raw_fallback() {
    let p=root("random");let b=bytes(MIN);let(h,n,k)=store(&p,&b).unwrap();
    assert_eq!((n,k),(1,b.len()));assert_eq!(fs::read(p.join("chunks").join(hex(&h))).unwrap(),b);
    assert_eq!(load(&p,h,b.len()).unwrap(),b);
}
#[test] fn old_raw_and_new_mixed_read() {
    let p=root("mixed");let mut b=bytes(MIN);b.extend(vec![0;MAX*2]);
    let(h,_,_)=legacy::store(&p,&b).unwrap();
    assert_eq!(load(&p,h,b.len()).unwrap(),b);
    let old:Vec<_>=fs::read_dir(p.join("chunks")).unwrap().map(|e|{let p=e.unwrap().path();let b=fs::read(&p).unwrap();(p,b)}).collect();
    *b.last_mut().unwrap()=42;let(h2,_,_)=store(&p,&b).unwrap();assert_eq!(load(&p,h2,b.len()).unwrap(),b);
    assert!(fs::read_dir(p.join(PACKED_DIR)).unwrap().count()>0);
    for(p,b)in old{assert_eq!(fs::read(p).unwrap(),b);}
    assert!(legacy::load(&p,h2,b.len()).is_err()); // one-way compatibility, explicit refusal
}
#[test] fn chunk_boundaries_match_legacy() {
    for (i,b) in [vec![0;MAX+1],bytes(MAX*2),vec![255;1],vec![1;MIN-1]].iter().enumerate(){
        let p=root(&format!("bound_new{i}"));let q=root(&format!("bound_old{i}"));
        let(h,_,_)=store(&p,b).unwrap();let(j,_,_)=legacy::store(&q,b).unwrap();assert_eq!(h,j);
        assert_eq!(fs::read(p.join("manifests").join(format!("{}.json",hex(&h)))).unwrap(),fs::read(q.join("manifests").join(format!("{}.json",hex(&h)))).unwrap());
        assert_eq!(load(&p,h,b.len()).unwrap(),*b);
    }
}
#[test] fn damaged_compressed_refuses() {
    let(p,b,h)=fixture("damaged");let path=packed_path(&p,&b);let mut z=fs::read(&path).unwrap();let n=z.len();z[n-1]^=1;fs::write(path,z).unwrap();assert!(load(&p,h,b.len()).is_err());
}
#[test] fn truncated_stream_refuses() {
    let(p,b,h)=fixture("truncated");let path=packed_path(&p,&b);let mut z=fs::read(&path).unwrap();z.pop();fs::write(path,z).unwrap();assert!(load(&p,h,b.len()).is_err());
}
#[test] fn trailing_and_concatenated_stream_refuse() {
    let b=vec![5;MIN];let z=encode(&b).unwrap();let mut trailing=z.clone();trailing.push(0);assert!(decode(&trailing,b.len()).is_err());
    let mut joined=z.clone();joined.extend(z);assert!(decode(&joined,b.len()).is_err());
}
#[test] fn bounded_expansion_and_wrong_length() {
    let z=encode(&vec![0;MAX*4]).unwrap();assert!(decode(&z,MAX).is_err());
    let z=encode(&[0;32]).unwrap();assert!(decode(&z,31).is_err());assert!(decode(&z,33).is_err());
    assert!(decode(&z,MAX+1).is_err());assert!(decode(&z,0).is_err());assert!(decode(&vec![0;MAX+1],32).is_err());
}
#[test] fn valid_stream_wrong_address_refuses() {
    let(p,b,h)=fixture("wrong_hash");fs::write(packed_path(&p,&b),encode(&vec![8;b.len()]).unwrap()).unwrap();assert!(load(&p,h,b.len()).is_err());
}
#[test] fn corrupt_raw_does_not_fallback_or_overwrite() {
    let(p,b,h)=fixture("raw_corrupt");let path=p.join("chunks").join(hex(&h));fs::write(&path,vec![9;b.len()]).unwrap();
    assert!(load(&p,h,b.len()).is_err());assert!(store(&p,&b).is_err());assert_eq!(fs::read(path).unwrap(),vec![9;b.len()]);
}
#[test] fn bad_manifest_and_body_bounds() {
    let(p,b,h)=fixture("bad_manifest");let path=p.join("manifests").join(format!("{}.json",hex(&h)));
    let mut v:Value=serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();v["chunks"][0][0]=json!(format!("../{}","x".repeat(61)));fs::write(&path,serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(load(&p,h,b.len()).is_err());assert!(store(&p,&b).is_err());assert!(load(&p,h,BODY_CAP+1).is_err());assert!(load(&p,h,0).is_err());assert!(store(&p,&[]).is_err());
}
#[test] fn missing_chunk_and_symlink_refuse() {
    let(p,b,h)=fixture("missing");let path=packed_path(&p,&b);fs::rename(&path,p.join("saved")).unwrap();assert!(load(&p,h,b.len()).is_err());
    std::os::unix::fs::symlink(p.join("saved"),path).unwrap();assert!(load(&p,h,b.len()).is_err());
}
#[test] fn atomic_publish_never_replaces() {
    let p=root("no_replace");let path=p.join("chunks/existing");fs::write(&path,b"original").unwrap();assert!(write_atomic(&p.join("tmp"),&path,b"changed").is_err());assert_eq!(fs::read(path).unwrap(),b"original");
}
#[test] #[ignore] fn crash_child() {
    let p=PathBuf::from(std::env::var_os("NSTORE_CRASH_ROOT").unwrap());let b=vec![13;MAX+7];store(&p,&b).unwrap();panic!("fault not reached");
}
#[test] fn crash_publication_retry() {
    let name=format!("{}::crash_child",module_path!().split_once("::").unwrap().1);
    for phase in ["chunk_temp_synced","chunk_published","manifest_temp_synced","manifest_published"] {
        let p=root(phase);let b=vec![13;MAX+7];let h: [u8;32]=Sha256::digest(&b).into();
        let status=Command::new(std::env::current_exe().unwrap()).args(["--ignored","--exact",&name,"--nocapture"])
            .env("NSTORE_CRASH_ROOT",&p).env("NSTORE_TEST_CRASH",phase).status().unwrap();
        use std::os::unix::process::ExitStatusExt;assert_eq!(status.signal(),Some(6));
        if phase=="manifest_published" {assert_eq!(load(&p,h,b.len()).unwrap(),b);} else {assert!(load(&p,h,b.len()).is_err());}
        assert!(fs::read_dir(p.join("tmp")).unwrap().count()>0);
        store(&p,&b).unwrap();assert_eq!(load(&p,h,b.len()).unwrap(),b);
    }
}
