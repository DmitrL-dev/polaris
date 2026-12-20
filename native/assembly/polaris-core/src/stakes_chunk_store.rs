//! NSTORE1: lossless mixed raw/zlib chunk store. Addresses always name RAW bytes.
//! Old chunks/manifests are never rewritten or deleted. New compressed chunks use
//! chunks-zlib-v1/<raw-sha256>; legacy chunks/<raw-sha256> remain readable.
//! No organism, lease, learning, RNG or event schema changes occur in this module.
use flate2::{write::ZlibEncoder, Compression, Decompress, FlushDecompress, Status};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const MIN: usize = 16 * 1024;
const MAX: usize = 256 * 1024;
const AVG_BITS: u32 = 16;
const MANIFEST_CAP: usize = 8 * 1024 * 1024;
const BODY_CAP: usize = 128 * 1024 * 1024;
const PACKED_DIR: &str = "chunks-zlib-v1";
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn require(ok: bool, reason: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(reason.into()) }
}
fn gear() -> [u64; 256] {
    let mut s: u64 = 0x5243_4B50_5431_0001;
    let mut t = [0u64; 256];
    for v in t.iter_mut() {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *v = z ^ (z >> 31);
    }
    t
}
fn cut(data: &[u8], g: &[u64; 256]) -> usize {
    if data.len() <= MIN { return data.len(); }
    let end = data.len().min(MAX);
    let mut h: u64 = 0;
    for (i, &b) in data.iter().enumerate().take(end).skip(MIN) {
        h = (h << 1).wrapping_add(g[b as usize]);
        if h >> (64 - AVG_BITS) == 0 { return i + 1; }
    }
    end
}
fn hex(b: &[u8]) -> String { b.iter().map(|v| format!("{v:02x}")).collect() }
fn address(name: &str) -> Result<(), String> {
    require(name.len() == 64 && name.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "chunk address syntax")
}
fn sync_dir(path: &Path) -> Result<(), String> {
    File::open(path).and_then(|f| f.sync_all()).map_err(|e| e.to_string())
}
fn read_optional(path: &Path, cap: usize) -> Result<Option<Vec<u8>>, String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        Ok(m) => require(m.is_file(), "store requires regular file")?,
    }
    let f = File::open(path).map_err(|e| e.to_string())?;
    require(f.metadata().map_err(|e| e.to_string())?.len() <= cap as u64, "store file cap")?;
    let mut b = Vec::new();
    f.take(cap as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?;
    require(b.len() <= cap, "store file growth")?;
    Ok(Some(b))
}
fn read_capped(path: &Path, cap: usize) -> Result<Vec<u8>, String> {
    read_optional(path, cap)?.ok_or_else(|| format!("missing store file: {}", path.display()))
}

// Publish without replacing an existing address. A stale temp after a process
// crash does not prevent a retry; create_new plus monotonic suffix avoids reuse.
// Hard linking is within one store filesystem. Directory fsync precedes return.
fn write_atomic(tmp_dir: &Path, path: &Path, bytes: &[u8]) -> Result<(), String> {
    let name = path.file_name().ok_or("atomic target name")?.to_string_lossy();
    let (tmp, mut f) = loop {
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let p = tmp_dir.join(format!("{name}.{}.{id}.tmp", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&p) {
            Ok(f) => break (p, f),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    };
    f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| e.to_string())?;
    #[cfg(test)] tests::crash_point(path, "temp_synced");
    fs::hard_link(&tmp, path).map_err(|e| e.to_string())?;
    sync_dir(path.parent().ok_or("target parent")?)?;
    #[cfg(test)] tests::crash_point(path, "published");
    fs::remove_file(tmp).map_err(|e| e.to_string())?;
    sync_dir(tmp_dir)
}
fn encode(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut z = ZlibEncoder::new(Vec::new(), Compression::new(1));
    z.write_all(bytes).map_err(|e| e.to_string())?;
    z.finish().map_err(|e| e.to_string())
}
fn decode(bytes: &[u8], length: usize) -> Result<Vec<u8>, String> {
    require(length > 0 && length <= MAX && bytes.len() <= MAX, "zlib chunk cap")?;
    // One spare byte detects oversized output; no attacker-controlled expansion.
    let mut out = vec![0; length + 1];
    let mut z = Decompress::new(true);
    let status = z.decompress(bytes, &mut out, FlushDecompress::Finish).map_err(|e| e.to_string())?;
    require(status == Status::StreamEnd && z.total_in() == bytes.len() as u64
        && z.total_out() == length as u64, "zlib stream boundary/length")?;
    out.truncate(length);
    Ok(out)
}
fn chunk(root: &Path, name: &str, length: usize) -> Result<Option<Vec<u8>>, String> {
    address(name)?;
    require(length > 0 && length <= MAX, "chunk length bound")?;
    let raw = match read_optional(&root.join("chunks").join(name), MAX)? {
        Some(b) => Some(b), // A corrupt raw file must not fall back to another copy.
        None => read_optional(&root.join(PACKED_DIR).join(name), MAX)?.map(|b| decode(&b, length)).transpose()?,
    };
    if let Some(b) = &raw {
        require(b.len() == length && hex(&Sha256::digest(b)) == name, "chunk raw address/length")?;
    }
    Ok(raw)
}

/// Counts new payload files and stored payload bytes, excluding FS metadata.
pub(super) fn store(root: &Path, body: &[u8]) -> Result<([u8; 32], usize, usize), String> {
    store_hashed(root, body, Sha256::digest(body).into())
}
pub(super) fn store_hashed(root: &Path, body: &[u8], hash: [u8; 32]) -> Result<([u8; 32], usize, usize), String> {
    store_hashed_guarded(root,body,hash,&mut |_,_|Ok(()))
}
/// A caller-owned admission hook precedes every new chunk/manifest write.
pub(super) fn store_hashed_guarded(root:&Path,body:&[u8],hash:[u8;32],
    before_write:&mut dyn FnMut(&Path,usize)->Result<(),String>)->Result<([u8;32],usize,usize),String>{
    require(!body.is_empty() && body.len() <= BODY_CAP, "body store cap")?;
    // The caller supplies a digest it has just computed. Load also verifies the whole body.
    let (chunks_dir, manifests_dir, tmp_dir) = (root.join("chunks"), root.join("manifests"), root.join("tmp"));
    let packed_dir = root.join(PACKED_DIR);
    fs::create_dir_all(&packed_dir).map_err(|e| e.to_string())?;
    sync_dir(root)?;
    let g = gear();
    let (mut pos, mut list, mut new_chunks, mut new_bytes) = (0usize, Vec::<Value>::new(), 0usize, 0usize);
    while pos < body.len() {
        let n = cut(&body[pos..], &g);
        let c = &body[pos..pos + n];
        let h = hex(&Sha256::digest(c));
        if chunk(root, &h, n)?.is_none() {
            let packed = encode(c)?;
            let (dir, bytes) = if packed.len() < n { (&packed_dir, packed.as_slice()) } else { (&chunks_dir, c) };
            before_write(&dir.join(&h),bytes.len())?;
            write_atomic(&tmp_dir, &dir.join(&h), bytes)?;
            new_chunks += 1;
            new_bytes += bytes.len();
        }
        list.push(json!([h, n]));
        pos += n;
    }
    let manifest = serde_json::to_vec(&json!({"body":hex(&hash), "length":body.len(), "chunks":list})).map_err(|e| e.to_string())?;
    require(manifest.len() <= MANIFEST_CAP, "manifest store cap")?;
    let path = manifests_dir.join(format!("{}.json", hex(&hash)));
    match read_optional(&path, MANIFEST_CAP)? {
        Some(old) => require(old == manifest, "existing manifest differs")?,
        None => {before_write(&path,manifest.len())?;write_atomic(&tmp_dir, &path, &manifest)?;},
    }
    Ok((hash, new_chunks, new_bytes))
}

pub(super) fn load(root: &Path, hash: [u8; 32], length: usize) -> Result<Vec<u8>, String> {
    require(length > 0 && length <= BODY_CAP, "body load cap")?;
    let m: Value = serde_json::from_slice(&read_capped(&root.join("manifests").join(format!("{}.json",hex(&hash))), MANIFEST_CAP)?).map_err(|e| e.to_string())?;
    require(m["body"] == hex(&hash) && m["length"] == length, "manifest body address/length")?;
    let list = m["chunks"].as_array().ok_or("manifest chunks")?;
    let mut body = Vec::with_capacity(length);
    for item in list {
        let name = item[0].as_str().ok_or("chunk name")?;
        let n = usize::try_from(item[1].as_u64().ok_or("chunk length")?).map_err(|_| "chunk length overflow")?;
        require(n > 0 && n <= MAX && n <= length - body.len(), "chunk length bound")?;
        let c = chunk(root, name, n)?.ok_or("missing chunk")?;
        body.extend_from_slice(&c);
    }
    require(body.len() == length && <[u8;32]>::from(Sha256::digest(&body)) == hash, "body address")?;
    Ok(body)
}

#[cfg(test)]
#[path = "stakes_chunk_store_tests.rs"]
mod tests;
