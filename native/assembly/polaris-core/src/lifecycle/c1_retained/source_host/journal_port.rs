//! Private, bounded request/ack channel to the matching durable Python bridge.
//! A cooperating trusted supervisor is required; hashes bind bytes, not identity
//! or user authorization. The stream must be separate from native stdout/stderr.
use super::{C1SourceFault, C1SourceSnapshot};
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

const SCHEMA: &str = "C1SourceBridge/2";
const MAX_WIRE_BYTES: usize = 32768; // Includes the final LF; one frame only.
const ACK_SECONDS: u64 = 30;

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}
fn valid_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

#[derive(Serialize)]
pub(super) struct Descriptor {
    ordinal: usize,
    kind: &'static str,
    org_before: usize,
    org_after: usize,
    branch: Option<&'static str>,
    t: Option<usize>,
    input_class: Option<usize>,
    input_sha: Option<String>,
    score_f32_bits: Option<u32>,
}
impl Descriptor {
    fn capture() -> Self {
        Self { ordinal: 95, kind: "CAPTURE", org_before: 93, org_after: 93,
            branch: None, t: None, input_class: None, input_sha: None, score_f32_bits: None }
    }
    pub(super) fn initialize() -> Self {
        Self { ordinal: 1, kind: "INITIALIZE", org_before: 0, org_after: 0,
            branch: None, t: None, input_class: None, input_sha: None, score_f32_bits: None }
    }
    pub(super) fn cycle(before: usize, t: Option<usize>, class: Option<usize>, input: &Array1<f32>) -> Self {
        let mut hasher = Sha256::new();
        for value in input { hasher.update(value.to_le_bytes()); }
        let input_sha = hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
        Self { ordinal: before + 2, kind: if t.is_some() { "PREFIX" } else { "HISTORY" },
            org_before: before, org_after: before + 1, branch: None, t, input_class: class,
            input_sha: Some(input_sha), score_f32_bits: Some(if t.is_some() { (-0.1f32).to_bits() } else { 0 }) }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Head { sequence: u64, sha256: String }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Acknowledgement {
    schema: String, context_sha: String, op: String, ordinal: usize,
    request_sha: String, accepted: bool, head: Head,
}

pub(super) struct JournalPort {
    stream: BufReader<UnixStream>,
    context_sha: String,
    last_head: Option<Head>,
    pending: Option<usize>,
    next_ordinal: usize,
    closed: bool,
}
impl JournalPort {
    pub(super) fn new(stream: UnixStream, context_sha: &str) -> Result<Self, C1SourceFault> {
        if !valid_digest(context_sha) { return Err(C1SourceFault::Context); }
        stream.set_write_timeout(Some(Duration::from_secs(ACK_SECONDS))).map_err(|_| C1SourceFault::Journal)?;
        Ok(Self { stream: BufReader::with_capacity(MAX_WIRE_BYTES, stream),
            context_sha: context_sha.to_string(), last_head: None,
            pending: None, next_ordinal: 1, closed: false })
    }

    fn read_frame(&mut self) -> Result<Vec<u8>, C1SourceFault> {
        let deadline = Instant::now() + Duration::from_secs(ACK_SECONDS);
        let mut frame = Vec::with_capacity(MAX_WIRE_BYTES);
        loop {
            let remaining = deadline.checked_duration_since(Instant::now()).ok_or(C1SourceFault::Journal)?;
            self.stream.get_ref().set_read_timeout(Some(remaining)).map_err(|_| C1SourceFault::Journal)?;
            let available = self.stream.fill_buf().map_err(|_| C1SourceFault::Journal)?;
            if available.is_empty() { return Err(C1SourceFault::Journal); }
            let end = available.iter().position(|byte| *byte == b'\n');
            let take = end.map_or(available.len(), |n| n + 1);
            if frame.len() + take > MAX_WIRE_BYTES { return Err(C1SourceFault::InvalidAcknowledgement); }
            frame.extend_from_slice(&available[..take]);
            self.stream.consume(take);
            if end.is_some() { frame.pop(); return Ok(frame); }
        }
    }

    fn exchange(&mut self, op: &str, ordinal: usize, request: serde_json::Value) -> Result<(), C1SourceFault> {
        if self.closed { return Err(C1SourceFault::Closed); }
        // Failure, unwind or bad acknowledgement cannot leave a reusable port.
        self.closed = true;
        let mut bytes = serde_json::to_vec(&request).map_err(|_| C1SourceFault::Journal)?;
        if bytes.len() + 1 > MAX_WIRE_BYTES { return Err(C1SourceFault::Journal); }
        let request_sha = digest(&bytes);
        bytes.push(b'\n');
        self.stream.get_mut().write_all(&bytes).map_err(|_| C1SourceFault::Journal)?;
        self.stream.get_mut().flush().map_err(|_| C1SourceFault::Journal)?;
        let ack: Acknowledgement = serde_json::from_slice(&self.read_frame()?).map_err(|_| C1SourceFault::InvalidAcknowledgement)?;
        if ack.schema != SCHEMA || ack.context_sha != self.context_sha || ack.op != op
            || ack.ordinal != ordinal || ack.request_sha != request_sha || !valid_digest(&ack.head.sha256)
            || ack.head.sequence == 0
            || self.last_head.as_ref().map_or(false, |head| ack.head.sequence <= head.sequence) {
            return Err(C1SourceFault::InvalidAcknowledgement);
        }
        if !ack.accepted { return Err(C1SourceFault::Refused); }
        self.last_head = Some(ack.head);
        self.closed = false;
        Ok(())
    }

    pub(super) fn begin(&mut self, descriptor: &Descriptor) -> Result<(), C1SourceFault> {
        if self.pending.is_some() || descriptor.ordinal != self.next_ordinal || descriptor.ordinal > 95 {
            self.closed = true; return Err(C1SourceFault::Cursor);
        }
        self.pending = Some(descriptor.ordinal); // Never undone after an uncertain reply.
        let request = json!({"schema": SCHEMA, "context_sha": self.context_sha,
            "op": "BEGIN", "descriptor": descriptor});
        self.exchange("BEGIN", descriptor.ordinal, request)
    }

    pub(super) fn begin_capture(&mut self) -> Result<(), C1SourceFault> {
        self.begin(&Descriptor::capture())
    }

    /// Incomplete/abandoned native capture must not leave a reusable connection.
    /// This shuts down only the owned channel, not any native or foreign process.
    pub(super) fn close_incomplete_capture(&mut self) {
        self.closed = true;
        let _ = self.stream.get_ref().shutdown(Shutdown::Both);
    }

    pub(super) fn end(&mut self, descriptor: &Descriptor, observed_cycle: usize,
        h_words: &[u32], state: &C1SourceSnapshot) -> Result<(), C1SourceFault>
    {
        if descriptor.kind == "CAPTURE" || self.pending != Some(descriptor.ordinal)
            || observed_cycle != descriptor.org_after {
            self.closed = true; return Err(C1SourceFault::Cursor);
        }
        let request = json!({"schema": SCHEMA, "context_sha": self.context_sha, "op": "END",
            "ordinal": descriptor.ordinal, "org_cycle": observed_cycle,
            "native": {"kind": descriptor.kind, "task_t": descriptor.t, "input_sha": descriptor.input_sha,
                "h_f32le_words": h_words,
                "cortex_constructor_calls": state.cortex_constructor_calls,
                "organism_constructor_calls": state.organism_constructor_calls,
                "native_cycle_calls": state.native_cycle_calls, "native_cycle_returns": state.native_cycle_returns}});
        self.exchange("END", descriptor.ordinal, request)?;
        self.pending = None;
        self.next_ordinal += 1;
        Ok(())
    }
}
