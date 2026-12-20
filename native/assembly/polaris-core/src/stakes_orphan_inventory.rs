//! Descriptive inventory, never authority or evidence of which physical attempt made a body.
//! Caller retains the canonical Lease and validates the published event history first.
use std::{collections::BTreeSet,fs,io::Read,path::Path};
use serde_json::Value;
use super::chunks;
fn check(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(s.into())}}
fn json(path:&Path,cap:usize)->Result<Value,String>{
 let f=fs::File::open(path).map_err(|e|format!("{}: {e}",path.display()))?;
 check(f.metadata().map_err(|e|e.to_string())?.len()<=cap as u64,"inventory file cap")?;
 let mut b=Vec::new();f.take(cap as u64+1).read_to_end(&mut b).map_err(|e|e.to_string())?;
 check(b.len()<=cap,"inventory file growth")?;
 serde_json::from_slice(&b).map_err(|e|e.to_string())
}
fn names(path:&Path)->Result<Vec<String>,String>{
 let mut v=vec![];for e in fs::read_dir(path).map_err(|e|e.to_string())?{
  let e=e.map_err(|e|e.to_string())?;check(e.file_type().map_err(|e|e.to_string())?.is_file(),"inventory requires regular files")?;
  v.push(e.file_name().into_string().map_err(|_|"inventory filename encoding")?);
 }v.sort();Ok(v)
}
fn address(s:&str)->Result<[u8;32],String>{
 check(s.len()==64&&s.bytes().all(|c|c.is_ascii_digit()||(b'a'..=b'f').contains(&c)),"inventory body address")?;
 let mut h=[0;32];for(i,b)in h.iter_mut().enumerate(){*b=u8::from_str_radix(&s[2*i..2*i+2],16).map_err(|e|e.to_string())?;}Ok(h)
}
pub(super) fn collect(root:&Path,through:usize,max_body_bytes:usize)->Result<Vec<String>,String>{
 let birth=json(&root.join("BIRTH_DONE.json"),1024*1024)?;
 let mut named=BTreeSet::new();
 let mut insert=|v:&Value|->Result<(),String>{let s=v["body_sha256"].as_str().ok_or("inventory named body")?;address(s)?;named.insert(s.to_string());Ok(())};
 insert(&birth)?;
 for c in 1..=through{
  let e=json(&root.join(format!("events/{c:08}.json")),1024*1024)?;
  check(e["cycle"]==c,"inventory event cycle")?;insert(&e)?;
 }
 let mut recorded=BTreeSet::new();
 for name in names(&root.join("recoveries"))?{
  check(name.ends_with(".json"),"inventory recovery filename")?;
  let v=json(&root.join("recoveries").join(name),2*1024*1024)?;
  for b in v["orphan_manifests"].as_array().ok_or("inventory prior recovery list")?{
   let s=b.as_str().ok_or("inventory prior body")?;address(s)?;
   check(recorded.insert(s.to_string()),"inventory duplicate prior body")?;
  }
 }
 let mut manifests=BTreeSet::new();
 for n in names(&root.join("manifests"))?{
  let s=n.strip_suffix(".json").ok_or("inventory manifest filename")?;address(s)?;manifests.insert(s.to_string());
 }
 check(named.is_subset(&manifests)&&recorded.is_subset(&manifests),"inventory missing named/recorded manifest")?;
 let new:Vec<_>=manifests.difference(&named).filter(|b|!recorded.contains(*b)).cloned().collect();
 // No malformed/unverifiable body can be made acceptable just by calling it an orphan.
 for b in &new{
  let m=json(&root.join("manifests").join(format!("{b}.json")),8*1024*1024)?;
  let length=usize::try_from(m["length"].as_u64().ok_or("inventory length")?).map_err(|_|"inventory length range")?;
  check(length<=max_body_bytes,"inventory body cap")?;
  let _=chunks::load(root,address(b)?,length)?;
 }
 Ok(new)
}
