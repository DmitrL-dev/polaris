//! Bounded opt-in continuation of ONE accepted BODY001 history.
//! No general restore API, owner export, clone, new world, or reset capability.
use super::*;
use native_restart_authority_v1::{Lease, MAX_PAYLOAD_BYTES};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
#[path = "restart_wire.rs"]
mod wire;

const ROOT: &str = "/nonexistent/polaris-fixtures/20261028/scont1_live001/native_work";
const OLD: &str = "/nonexistent/polaris-fixtures/20261028/scont1_body001/native_work/output";
const BODY_HASH: &str = "68dd543079f02049beca1e1799d459afa636867b76bbf5b4d133a4f589e7afd4";
const PREFIX_HASH: &str = "3fa6b9df110d3dffbaf686d091c9a761a9dc46a65d6f6d5962cffe31091441f3";
const SCHEMA: &str = "scont1-one-canonical-live-history-v1";

fn require(ok: bool, why: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(why.into()) }
}
fn hash(b: &[u8]) -> [u8;32] { Sha256::digest(b).into() }
fn hex(b: &[u8]) -> String { b.iter().map(|v| format!("{v:02x}")).collect() }
fn read(path: &Path, cap: usize) -> Result<Vec<u8>, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    require(f.metadata().map_err(|e|e.to_string())?.len() <= cap as u64, "read cap")?;
    let mut b = Vec::new(); f.take(cap as u64 + 1).read_to_end(&mut b).map_err(|e|e.to_string())?;
    require(b.len() <= cap, "read growth")?; Ok(b)
}
fn write_new(path: &Path, b: &[u8]) -> Result<(), String> {
    let mut f = OpenOptions::new().create_new(true).write(true).open(path).map_err(|e|e.to_string())?;
    f.write_all(b).and_then(|_|f.sync_all()).map_err(|e|e.to_string())?;
    File::open(path.parent().ok_or("parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
fn store() -> std::path::PathBuf { Path::new(ROOT).join("store") }
fn identity() -> [u8;32] { hash(format!("{SCHEMA}|{ROOT}|{BODY_HASH}|{PREFIX_HASH}").as_bytes()) }

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema: String, identity: [u8;32], origin_body: String,
    generation: u64, cycle: usize,
    #[serde(with = "wire::bytes")]
    body: Vec<u8>,
    receipts: Vec<String>,
}
impl Envelope {
    fn encode(&self) -> Result<Vec<u8>, String> {
        crate::bounded_cbor::encode_raw(self, MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())
    }
    fn decode(bytes: &[u8]) -> Result<Self, String> {
        require(bytes.len() <= MAX_PAYLOAD_BYTES, "Lease payload limit")?;
        wire::bounded_cbor(bytes)?;
        let e: Self = ciborium::from_reader(bytes).map_err(|e|e.to_string())?;
        require(e.schema == SCHEMA && e.identity == identity() && e.origin_body == BODY_HASH, "history identity")?;
        require((16..=26).contains(&e.cycle) && e.receipts.len() == e.cycle, "history length/cycle")?;
        let prefix = e.receipts[..16].join("\n") + "\n";
        require(hex(&hash(prefix.as_bytes())) == PREFIX_HASH, "historical receipts changed")?;
        for (i, line) in e.receipts.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e|e.to_string())?;
            require(v["cycle"].as_u64() == Some(i as u64+1), "receipt identity/order")?;
        }
        Ok(e)
    }
}
struct State { owner: Organism, world: World, controller: Controller, cycle: usize, dead: bool }
impl State {
    fn decode(e: &Envelope) -> Result<Self, String> {
        let (owner, world, controller, cycle, dead) = checkpoint_body::restore_parts(&e.body)?;
        require(cycle == e.cycle, "body/history cycle")?;
        let last: serde_json::Value = serde_json::from_str(e.receipts.last().ok_or("receipt absent")?).map_err(|e|e.to_string())?;
        require(last["atp_after_effect"].as_f64() == Some(owner.metabolism.atp as f64)
            && last["reserve_after_regen"].as_f64() == Some(world.reserve as f64)
            && last["alive_after_effect"].as_bool() == Some(!dead), "body/receipt ledger")?;
        Ok(Self { owner, world, controller, cycle, dead })
    }
}

// This type, including all of its constructors, is private to this module.
// A successful open has committed its new generation before the caller can step.
struct Live { lease: Lease, image: Envelope, state: Option<State>, poisoned: bool }
impl Live {
    fn open(expected_cycle: usize) -> Result<Self, String> {
        let mut lease = Lease::open_existing(&store(), identity()).map_err(|e|format!("open: {e}"))?;
        let mut image = Envelope::decode(&lease.payload().map_err(|e|e.to_string())?)?;
        require(image.cycle == expected_cycle, "stale native boundary")?;
        let state = State::decode(&image)?;
        image.generation = image.generation.checked_add(1).ok_or("generation overflow")?;
        let payload = image.encode()?; // no native effects during load or generation entry
        let h = lease.head(); let op = h.last_operation.checked_add(1).ok_or("operation overflow")?;
        lease.begin(h.revision, op).map_err(|e|e.to_string())?;
        lease.publish(op, &payload).map_err(|e|e.to_string())?;
        Ok(Self { lease, image, state: Some(state), poisoned: false })
    }
    fn summary(&self) -> Result<serde_json::Value, String> {
        let s = self.state.as_ref().ok_or("no admitted state")?;
        Ok(serde_json::json!({"cycle":s.cycle,"generation":self.image.generation,
            "revision":self.lease.head().revision,"operation":self.lease.head().last_operation,
            "atp":s.owner.metabolism.atp,"reserve":s.world.reserve,"world_draws":s.world.draws,
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "learning":s.controller.learning_state(),"new_births":0}))
    }
    fn step(&mut self, crash_on_request: bool) -> Result<serde_json::Value, String> {
        require(!self.poisoned, "poisoned live wrapper")?;
        let current = self.state.as_ref().ok_or("no state")?;
        require(!current.dead && current.cycle < 26
            && current.owner.stakes_cycle_guard.is_owned_ready(), "not ready/dead/bounded horizon")?;
        self.poisoned = true;
        let h = self.lease.head(); let op = h.last_operation.checked_add(1).ok_or("operation overflow")?;
        self.lease.begin(h.revision, op).map_err(|e|e.to_string())?;
        // All state and receipt effects occur after durable dirty admission.
        let State { mut owner, world, controller, cycle, dead } = self.state.take().ok_or("state consumed")?;
        let mut session = StakesLifeSession { owner: &mut owner, world, controller, cycle, dead, poisoned:false };
        let receipt = session.step(&Array1::zeros(1024), |_| EvalResult {
            score:0.0, event_type:"SCONT1_BODY".into() }).map_err(|e|format!("native step: {e:?}"))?;
        let record = serde_json::to_string(&receipt).map_err(|e|e.to_string())?;
        let audit = serde_json::json!({"generation":self.image.generation,"operation":op,
            "prior_revision":h.revision,"receipt":receipt,"committed":false});
        write_new(&Path::new(ROOT).join(format!("effect_{:03}.json",session.cycle)),
            &serde_json::to_vec_pretty(&audit).map_err(|e|e.to_string())?)?;
        if crash_on_request && receipt.action == StakesAction::Request {
            // Explicit injected failure AFTER paid effect/learning, BEFORE publish.
            // The audit is evidence, never a recovery grant or a new observation.
            std::process::exit(86);
        }
        let body = checkpoint_body::encode_session(&session)?;
        self.image.body = body; self.image.cycle = session.cycle; self.image.receipts.push(record);
        let payload = self.image.encode()?;
        self.lease.publish(op, &payload).map_err(|e|e.to_string())?;
        let StakesLifeSession { world, controller, cycle, dead, .. } = session;
        self.state = Some(State { owner, world, controller, cycle, dead });
        self.poisoned = false;
        self.summary()
    }
}

fn import() -> Result<serde_json::Value, String> {
    // One exact accepted historical boundary, no arbitrary caller-provided image.
    let body = read(&Path::new(OLD).join("BODY_DATA_16.cbor"), MAX_PAYLOAD_BYTES)?;
    let prefix = read(&Path::new(OLD).join("STEPS.jsonl"), 1024*1024)?;
    require(body.len() == 57357940 && hex(&hash(&body)) == BODY_HASH
        && prefix.len() == 8770 && hex(&hash(&prefix)) == PREFIX_HASH, "trusted import pins")?;
    let receipts = std::str::from_utf8(&prefix).map_err(|e|e.to_string())?.lines().map(str::to_owned).collect();
    let e = Envelope { schema:SCHEMA.into(), identity:identity(), origin_body:BODY_HASH.into(),
        generation:0, cycle:16, body, receipts };
    let bytes = e.encode()?;
    let checked = Envelope::decode(&bytes)?;
    let state = State::decode(&checked)?;
    require(state.owner.metabolism.atp.to_bits() == 32.0_f32.to_bits()
        && state.controller.learning_state().ok_or("learner absent")?.updates == 12, "import baseline")?;
    drop(state); // inert admission copy cannot act
    let lease = Lease::bootstrap(&store(), identity(), &bytes).map_err(|e|e.to_string())?;
    let result = serde_json::json!({"status":"IMPORTED_NO_NATIVE","cycle":16,"generation":0,
        "revision":lease.head().revision,"new_births":0,"native_cycles":0,
        "body_sha256":BODY_HASH,"receipt_prefix_sha256":PREFIX_HASH});
    drop(lease); Ok(result)
}

/// Deliberately narrow qualification entry; paths/history/sequence fixed in source.
/// File-system operator is trusted; copied stores/rollback/hostile writes excluded.
pub fn continuity_probe(mode: &str) -> Result<serde_json::Value, String> {
    require(fs::canonicalize(ROOT).map_err(|e|e.to_string())? == Path::new(ROOT), "canonical root")?;
    match mode {
        "import" => import(),
        "duplicate" => {
            match Lease::bootstrap(&store(), identity(), b"forbidden duplicate") {
                Err(native_restart_authority_v1::Error::NamespaceExists) => Ok(serde_json::json!({"status":"DUPLICATE_REFUSED","native_cycles":0})),
                _ => Err("duplicate namespace not refused".into()),
            }
        }
        "stale" => {
            require(matches!(Live::open(999), Err(e) if e == "stale native boundary"), "stale boundary not refused")?;
            Ok(serde_json::json!({"status":"STALE_REFUSED","native_cycles":0}))
        }
        "locked" => {
            match Lease::open_existing(&store(),identity()) {
                Err(native_restart_authority_v1::Error::Locked) => Ok(serde_json::json!({"status":"LOCKED_REFUSED","native_cycles":0})),
                _ => Err("second process not locked out".into()),
            }
        }
        "step17" | "step18" | "crash" => {
            let expected = match mode {"step17"=>16,"step18"=>17,_=>18};
            let mut live = Live::open(expected)?;
            let before = live.summary()?;
            let child = std::process::Command::new(std::env::current_exe().map_err(|e|e.to_string())?)
                .arg("locked").output().map_err(|e|e.to_string())?;
            require(child.status.success(), "live child lock control failed")?;
            let lock: serde_json::Value = serde_json::from_slice(&child.stdout).map_err(|e|e.to_string())?;
            require(lock["status"] == "LOCKED_REFUSED", "child lock evidence")?;
            write_new(&Path::new(ROOT).join(format!("{mode}_entry.json")),
                &serde_json::to_vec_pretty(&serde_json::json!({"before":before,"lock_control":lock})).map_err(|e|e.to_string())?)?;
            let mut after = before.clone();
            for _ in 0..if mode == "crash" {8} else {1} { after = live.step(mode == "crash")?; }
            Ok(serde_json::json!({"status":if mode == "crash" {"NO_REQUEST_COVERAGE"} else {"STEP_PUBLISHED"},
                "before":before,"after":after,"lock_control":lock}))
        }
        "dirty" => {
            match Lease::open_existing(&store(),identity()) {
                Err(native_restart_authority_v1::Error::Dirty {revision,operation}) => Ok(serde_json::json!({
                    "status":"DIRTY_REFUSED","revision":revision,"operation":operation,"native_cycles":0})),
                _ => Err("dirty history not refused".into()),
            }
        }
        _ => Err("unknown mode".into()),
    }
}
