//! Cursor bookkeeping to embed in an existing owner payload. No ATP tariff or authority is created here.
use super::{cbor, cursor, hash, need, R};
#[cfg(test)]
use super::decode;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub job: String,
    pub attempt: u64,
    pub cursor_sha: String,
    pub cap: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Disposition {
    Reserved,
    Completed { next_sha: String, used: u64, work_after: cursor::Work },
    Lost { lower: u64, upper: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attempt { pub proposal: Proposal, pub disposition: Disposition }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    schema: String,
    pub id: String,
    binding: cursor::Binding,
    initial_sha: String,
    initial_work: cursor::Work,
    pub cursor: Vec<u8>,
    pub cursor_sha: String,
    pub work: cursor::Work,
    pub limit: u64,
    pub reserved: u64,
    pub attempts: Vec<Attempt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retained: Option<cursor::RetentionProof>,
}

impl Job {
    pub fn binding(&self) -> &cursor::Binding { &self.binding }
    pub fn retained(&self) -> Option<&cursor::RetentionProof> { self.retained.as_ref() }
    pub fn new(binding: cursor::Binding, bytes: Vec<u8>, limit: u64) -> R<Self> {
        let sha = hash(&bytes);
        let cursor = cursor::Cursor::restore(&bytes, &sha, &binding)?;
        let id = hash(&cbor(&("SCURJ1", &binding, &sha, limit))?);
        let work = cursor.work();
        let s = Self { schema: "self2-job-v1".into(), id, binding, initial_sha: sha.clone(), initial_work: work,
            cursor: bytes, cursor_sha: sha, work, limit, reserved: 0, attempts: vec![], retained: None };
        s.validate()?;
        Ok(s)
    }
    pub fn pending(&self) -> Option<&Attempt> {
        self.attempts.last().filter(|x| matches!(x.disposition, Disposition::Reserved))
    }
    pub fn proposal(&self, cap: u64) -> Proposal {
        Proposal { job: self.id.clone(), attempt: self.attempts.len() as u64 + 1, cursor_sha: self.cursor_sha.clone(), cap }
    }
    pub fn restore_cursor(&self) -> R<cursor::Cursor> {
        cursor::Cursor::restore(&self.cursor, &self.cursor_sha, &self.binding)
    }
    pub fn validate(&self) -> R<()> {
        need(self.schema == "self2-job-v1" && self.limit > 0 && self.attempts.len() <= 1024, "job schema/bounds")?;
        need(self.id == hash(&cbor(&("SCURJ1", &self.binding, &self.initial_sha, self.limit))?), "job binding")?;
        let c = self.restore_cursor()?;
        need(c.work() == self.work, "job cursor/work mismatch")?;
        let (mut sha, mut work, mut reserved) = (self.initial_sha.clone(), self.initial_work, 0u64);
        for (i, a) in self.attempts.iter().enumerate() {
            let p = &a.proposal;
            need(p.job == self.id && p.attempt == i as u64 + 1 && p.cursor_sha == sha && p.cap > 0,
                "attempt identity/order/source")?;
            reserved = reserved.checked_add(p.cap).ok_or("reservation overflow")?;
            match &a.disposition {
                Disposition::Reserved => need(i + 1 == self.attempts.len(), "nonterminal reservation")?,
                Disposition::Lost { lower, upper } => need(*lower == 0 && *upper == p.cap, "lost work bounds")?,
                Disposition::Completed { next_sha, used, work_after } => {
                    need(*used > 0 && *used <= p.cap && next_sha != &sha, "completion work bounds")?;
                    need(delta(work, *work_after)? == *used, "completion work delta")?;
                    sha = next_sha.clone(); work = *work_after;
                }
            }
        }
        need(reserved == self.reserved && reserved <= self.limit && sha == self.cursor_sha && work == self.work,
            "job accounting/current cursor")?;
        if let Some(proof) = &self.retained {
            need(self.pending().is_none() && c.result().is_none(), "retained job pending/full outcome")?;
            cursor::Cursor::verify_retention(&self.cursor, &self.cursor_sha, &self.binding, proof)?;
        }
        Ok(())
    }
    pub fn reserve(&self, p: &Proposal) -> R<Self> {
        self.validate()?;
        need(self.retained.is_none(), "job retained: no further reservation")?;
        need(self.pending().is_none(), "reservation already pending")?;
        need(self.restore_cursor()?.result().is_none(), "job already complete")?;
        need(p == &self.proposal(p.cap), "stale or foreign proposal")?;
        need(p.cap > 0 && p.cap <= self.limit - self.reserved, "work allowance exhausted")?;
        let mut n = self.clone();
        n.reserved += p.cap;
        n.attempts.push(Attempt { proposal: p.clone(), disposition: Disposition::Reserved });
        n.validate()?; Ok(n)
    }
    pub fn settle(&self, p: &Proposal, output: Option<Vec<u8>>) -> R<Self> {
        self.validate()?;
        need(self.pending().map(|a| &a.proposal) == Some(p), "no matching pending reservation")?;
        let mut n = self.clone();
        let disposition = if let Some(bytes) = output {
            let sha = hash(&bytes);
            let c = cursor::Cursor::restore(&bytes, &sha, &self.binding)?;
            let used = delta(self.work, c.work())?;
            need(used > 0 && used <= p.cap, "settlement exceeds reservation")?;
            n.cursor = bytes; n.cursor_sha = sha.clone(); n.work = c.work();
            Disposition::Completed { next_sha: sha, used, work_after: n.work }
        } else { Disposition::Lost { lower: 0, upper: p.cap } };
        n.attempts.last_mut().ok_or("missing attempt")?.disposition = disposition;
        n.validate()?; Ok(n)
    }

    /// Data-only closure. It grants no action rights, refunds nothing and cannot erase pending work.
    pub fn retain(&self, proof: &cursor::RetentionProof) -> R<Self> {
        self.validate()?;
        need(self.pending().is_none(), "cannot retain pending job")?;
        need(self.restore_cursor()?.result().is_none(), "full outcome already exists")?;
        cursor::Cursor::verify_retention(&self.cursor, &self.cursor_sha, &self.binding, proof)?;
        let mut n = self.clone();
        n.retained = Some(proof.clone());
        n.validate()?; Ok(n)
    }

    /// Explicit opt-in settlement. Legacy settle() and old jobs remain unchanged.
    pub fn settle_retaining(&self, p: &Proposal, output: Option<Vec<u8>>) -> R<Self> {
        let n = self.settle(p, output)?;
        let c = n.restore_cursor()?;
        if c.result().is_some() { return Ok(n); }
        match c.retention_proof()? {
            Some(proof) => n.retain(&proof),
            None => Ok(n),
        }
    }
}

fn delta(a: cursor::Work, b: cursor::Work) -> R<u64> {
    let mut total = 0u64;
    for (old, new) in [(a.prepare,b.prepare),(a.model_attempt,b.model_attempt),(a.score,b.score),(a.finish,b.finish)] {
        total = total.checked_add(new.checked_sub(old).ok_or("work rollback")?).ok_or("work sum overflow")?;
    }
    Ok(total)
}

#[cfg(test)]
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub resident_image: Vec<u8>,
    pub resident_sha: String,
    pub job: Job,
}
#[cfg(test)]
impl Envelope {
    pub fn validate(&self) -> R<()> {
        need(hash(&self.resident_image) == self.resident_sha, "resident image hash")?;
        self.job.validate()
    }
    pub fn bytes(&self) -> R<Vec<u8>> { self.validate()?; cbor(self) }
    pub fn from_bytes(b: &[u8]) -> R<Self> { let v: Self = decode(b)?; v.validate()?; Ok(v) }
}

#[cfg(test)]
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Request {
    Reserve(Proposal), Execute(Proposal),
    ExecuteRetaining(Proposal), Retain(cursor::RetentionProof),
}

/// Validate a saved transition without executing model work or consulting a mutable world.
#[cfg(test)]
pub fn validate_transition(before: &Envelope, request: &Request, after: &Envelope) -> R<()> {
    before.validate()?; after.validate()?;
    let mut expected = before.clone();
    expected.job = match request {
        Request::Reserve(p) => before.job.reserve(p)?,
        Request::Execute(p) | Request::ExecuteRetaining(p) => {
            let record = after.job.attempts.last().ok_or("missing settlement")?;
            let output = match record.disposition {
                Disposition::Completed { .. } => Some(after.job.cursor.clone()),
                Disposition::Lost { .. } => None,
                Disposition::Reserved => return Err("execute did not settle reservation".into()),
            };
            if matches!(request, Request::ExecuteRetaining(_)) {
                before.job.settle_retaining(p, output)?
            } else {
                before.job.settle(p, output)?
            }
        },
        Request::Retain(proof) => before.job.retain(proof)?,
    };
    need(expected == *after, "candidate changed unrelated owner/job fields")
}
