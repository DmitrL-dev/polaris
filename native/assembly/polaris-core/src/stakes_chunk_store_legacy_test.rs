//! NRSENSE1 body store: the RCKPT1 content-addressed chunk layout, exact bytes only.
//! NRSENSE3: every chunk and manifest is written to tmp/ and renamed into place, so an
//! interrupted write never leaves a truncated file under a final address.
//! Chunk boundaries come from the bytes (gear hash over the last 64 bytes, top 16 bits
//! zero, 16..256 KiB), so the layout equals what the RCKPT1 tool and its verifier produce.
//! A body is an ordered manifest of chunk addresses. NRLEARN2: the caller passes the body address it
//! already computed, and loading checks chunk lengths and then the whole body address and length; the
//! whole SHA256 authenticates every byte, so chunk addresses are not hashed again here. Nothing is decoded.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

const MIN: usize = 16 * 1024;
const MAX: usize = 256 * 1024;
const AVG_BITS: u32 = 16;
const MANIFEST_CAP: usize = 8 * 1024 * 1024;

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
    if data.len() <= MIN {
        return data.len();
    }
    let end = data.len().min(MAX);
    let mut h: u64 = 0;
    for (i, &b) in data.iter().enumerate().take(end).skip(MIN) {
        h = (h << 1).wrapping_add(g[b as usize]);
        if h >> (64 - AVG_BITS) == 0 {
            return i + 1;
        }
    }
    end
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| format!("{path:?}: {e}"))?;
    f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| format!("{path:?}: {e}"))
}

fn write_atomic(tmp_dir: &Path, path: &Path, bytes: &[u8]) -> Result<(), String> {
    let name = path.file_name().ok_or("atomic target name")?.to_string_lossy().into_owned();
    let tmp = tmp_dir.join(format!("{name}.{}.tmp", std::process::id()));
    write_new(&tmp, bytes)?;
    require(!path.exists(), "atomic target already exists")?;
    fs::rename(&tmp, path).map_err(|e| format!("{path:?}: {e}"))
}

fn sync_dir(path: &Path) -> Result<(), String> {
    File::open(path).and_then(|f| f.sync_all()).map_err(|e| format!("{path:?}: {e}"))
}

fn read_capped(path: &Path, cap: usize) -> Result<Vec<u8>, String> {
    let f = File::open(path).map_err(|e| format!("{path:?}: {e}"))?;
    require(f.metadata().map_err(|e| e.to_string())?.len() <= cap as u64, "store file cap")?;
    let mut b = Vec::new();
    f.take(cap as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?;
    require(b.len() <= cap, "store file growth")?;
    Ok(b)
}

/// Writes the chunks this body does not share with earlier bodies, then its manifest.
/// Returns (body address, new chunks, new bytes).
pub(super) fn store(root: &Path, body: &[u8]) -> Result<([u8; 32], usize, usize), String> {
    store_hashed(root, body, Sha256::digest(body).into())
}

/// Stores a body whose SHA256 the caller has just computed from these same bytes.
pub(super) fn store_hashed(root: &Path, body: &[u8], hash: [u8; 32]) -> Result<([u8; 32], usize, usize), String> {
    let (chunks_dir, manifests_dir, tmp_dir) = (root.join("chunks"), root.join("manifests"), root.join("tmp"));
    let g = gear();
    let (mut pos, mut list, mut new_chunks, mut new_bytes) = (0usize, Vec::<Value>::new(), 0usize, 0usize);
    while pos < body.len() {
        let n = cut(&body[pos..], &g);
        let c = &body[pos..pos + n];
        let h: [u8; 32] = Sha256::digest(c).into();
        let path = chunks_dir.join(hex(&h));
        match fs::metadata(&path) {
            Ok(m) => require(m.len() == n as u64, "existing chunk length")?,
            Err(_) => {
                write_atomic(&tmp_dir, &path, c)?;
                new_chunks += 1;
                new_bytes += n;
            }
        }
        list.push(json!([hex(&h), n]));
        pos += n;
    }
    sync_dir(&chunks_dir)?;
    let manifest = json!({"body": hex(&hash), "length": body.len(), "chunks": list});
    write_atomic(&tmp_dir, &manifests_dir.join(format!("{}.json", hex(&hash))),
                 &serde_json::to_vec(&manifest).map_err(|e| e.to_string())?)?;
    sync_dir(&manifests_dir)?;
    Ok((hash, new_chunks, new_bytes))
}

/// Rebuilds one body from its manifest; refuses on any chunk length or whole-body mismatch.
pub(super) fn load(root: &Path, hash: [u8; 32], length: usize) -> Result<Vec<u8>, String> {
    let m: Value = serde_json::from_slice(&read_capped(&root.join("manifests").join(format!("{}.json", hex(&hash))),
        MANIFEST_CAP)?).map_err(|e| e.to_string())?;
    require(m["body"] == hex(&hash) && m["length"] == length, "manifest body address/length")?;
    let list = m["chunks"].as_array().ok_or("manifest chunks")?;
    let mut body = Vec::with_capacity(length);
    for item in list {
        let (name, n) = (item[0].as_str().ok_or("chunk name")?, item[1].as_u64().ok_or("chunk length")? as usize);
        require(n > 0 && n <= MAX && body.len() + n <= length, "chunk length bound")?;
        let c = read_capped(&root.join("chunks").join(name), MAX)?;
        require(c.len() == n && name.len() == 64, "chunk length/name")?;
        body.extend_from_slice(&c);
    }
    require(body.len() == length && <[u8; 32]>::from(Sha256::digest(&body)) == hash, "body address")?;
    Ok(body)
}
