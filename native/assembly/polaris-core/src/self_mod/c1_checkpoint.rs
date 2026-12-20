//! Declared SelfMod state on one retained slot. Source candidate, not admission.
//! Instant values are copied, never recreated from the current clock. The first
//! baseline record is an immutable same-process anchor, not a portable timestamp.
//! Signed deltas must round-trip exactly through Instant::Eq. An empty baseline
//! cannot supply an anchor for a later clock write: that path explicitly refuses.
use super::{Modification, ModificationRecord, ModificationStatus, SelfMod};
use std::mem::size_of;
use std::time::Instant;

const LIMIT: usize = 200_000_000;
const MAGIC: &[u8; 8] = b"C1SLF001";
type Result<T> = std::result::Result<T, C1SelfModFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SelfModFault {
    Platform, Cycle, Owner, MissingAnchor, InstantRange, Overflow, Grant,
    Allocation, Capacity, Image, Values,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1SelfModNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}

pub(crate) struct C1SelfModCheckpoint {
    owner: *const SelfMod,
    saved: SelfMod,
    anchor: Option<Instant>,
    heap_request: usize,
}
pub(crate) struct C1StagedSelfMod<'a> {
    baseline: &'a C1SelfModCheckpoint,
    values: SelfMod,
}
pub(crate) struct C1BoundSelfModRestore<'a> {
    baseline: &'a C1SelfModCheckpoint,
    target: &'a mut SelfMod,
    values: SelfMod,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1SelfModFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1SelfModFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1SelfModFault::Platform);
    }
    Ok(())
}

enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1SelfModFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) { return Err(C1SelfModFault::Image); }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1SelfModFault::Overflow)?.to_le_bytes())
    }
    fn number(&mut self, value: f32) -> Result<()> { self.put(&value.to_bits().to_le_bytes()) }
    fn string(&mut self, value: &String) -> Result<()> {
        self.word(value.len())?; self.word(value.capacity())?; self.put(value.as_bytes())
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode {
            Mode::Count => self.position, Mode::Write(out) => out.len(), Mode::Compare(input) => input.len(),
        };
        if self.position != length { return Err(C1SelfModFault::Image); }
        Ok(length)
    }
}

// No now(), elapsed(), saturating subtraction, debug-string encoding or raw
// representation access. The reverse equality check excludes a lossy delta.
fn encode_instant(value: Instant, anchor: Option<Instant>, out: &mut Wire<'_>) -> Result<()> {
    let anchor = anchor.ok_or(C1SelfModFault::MissingAnchor)?;
    let (negative, duration) = if value >= anchor {
        let duration = value.checked_duration_since(anchor).ok_or(C1SelfModFault::InstantRange)?;
        if anchor.checked_add(duration) != Some(value) { return Err(C1SelfModFault::InstantRange); }
        (false, duration)
    } else {
        let duration = anchor.checked_duration_since(value).ok_or(C1SelfModFault::InstantRange)?;
        if anchor.checked_sub(duration) != Some(value) { return Err(C1SelfModFault::InstantRange); }
        (true, duration)
    };
    out.put(&[u8::from(negative)])?;
    out.put(&duration.as_secs().to_le_bytes())?;
    out.put(&duration.subsec_nanos().to_le_bytes())
}
fn encode_proposal(value: &Modification, out: &mut Wire<'_>) -> Result<()> {
    match value {
        Modification::None => out.put(&[0]),
        Modification::PlasticityBurst { factor } => { out.put(&[1])?; out.number(*factor) },
        Modification::ResetGateBias => out.put(&[2]),
        Modification::PruneWeakDirection { dir_index } => { out.put(&[3])?; out.word(*dir_index) },
        Modification::AdjustMyelinThreshold { new_threshold } => { out.put(&[4])?; out.number(*new_threshold) },
        Modification::ApplyPrimitive { primitive_name } => { out.put(&[5])?; out.string(primitive_name) },
    }
}
fn encode(source: &SelfMod, anchor: Option<Instant>, mode: Mode<'_>) -> Result<usize> {
    platform()?;
    let SelfMod { history, cooldown, last_mod_cycle, pain_threshold, negative_streak, whiteboard_mode } = source;
    let mut out = Wire { mode, position: 0 };
    out.put(MAGIC)?; out.word(64)?; out.word(6)?;
    // The typed anchor is retained in this checkpoint. Bytes are meaningful only
    // in its original owner/domain; this is not a standalone deserialization API.
    out.put(&[u8::from(anchor.is_some())])?;
    out.word(history.len())?; out.word(history.capacity())?;
    for record in history {
        let ModificationRecord { cycle, proposal, status, timestamp } = record;
        out.word(*cycle)?; encode_proposal(proposal, &mut out)?;
        out.put(&[match status { ModificationStatus::Applied => 0,
            ModificationStatus::Rejected => 1, ModificationStatus::Reverted => 2 }])?;
        encode_instant(*timestamp, anchor, &mut out)?;
    }
    out.word(*cooldown)?; out.word(*last_mod_cycle)?; out.word(*pain_threshold)?;
    out.word(*negative_streak)?; out.put(&[u8::from(*whiteboard_mode)])?;
    out.finish()
}
fn heap(source: &SelfMod) -> Result<usize> {
    let mut n = allocation::<ModificationRecord>(source.history.capacity())?;
    for record in &source.history {
        if let Modification::ApplyPrimitive { primitive_name } = &record.proposal {
            n = add(n, primitive_name.capacity())?;
        }
    }
    Ok(n)
}
pub(crate) fn checkpoint_needs(source: &SelfMod) -> Result<C1SelfModNeeds> {
    let anchor = source.history.first().map(|r| r.timestamp);
    let image_bytes = encode(source, anchor, Mode::Count)?;
    Ok(C1SelfModNeeds { heap_request: heap(source)?, image_bytes })
}
fn exact_string(source: &String) -> Result<String> {
    let mut value = String::new();
    value.try_reserve_exact(source.capacity()).map_err(|_| C1SelfModFault::Allocation)?;
    if value.capacity() != source.capacity() { return Err(C1SelfModFault::Capacity); }
    value.push_str(source);
    Ok(value)
}
fn copy_proposal(source: &Modification) -> Result<Modification> {
    Ok(match source {
        Modification::None => Modification::None,
        Modification::PlasticityBurst { factor } => Modification::PlasticityBurst { factor: *factor },
        Modification::ResetGateBias => Modification::ResetGateBias,
        Modification::PruneWeakDirection { dir_index } => Modification::PruneWeakDirection { dir_index: *dir_index },
        Modification::AdjustMyelinThreshold { new_threshold } => Modification::AdjustMyelinThreshold { new_threshold: *new_threshold },
        Modification::ApplyPrimitive { primitive_name } => Modification::ApplyPrimitive { primitive_name: exact_string(primitive_name)? },
    })
}
fn copy_organ(source: &SelfMod, anchor: Option<Instant>, grant: usize) -> Result<SelfMod> {
    encode(source, anchor, Mode::Count)?;
    let needed = heap(source)?;
    if grant > LIMIT || needed > grant { return Err(C1SelfModFault::Grant); }
    let mut history = Vec::new();
    history.try_reserve_exact(source.history.capacity()).map_err(|_| C1SelfModFault::Allocation)?;
    if history.capacity() != source.history.capacity() { return Err(C1SelfModFault::Capacity); }
    for record in &source.history {
        let ModificationRecord { cycle, proposal, status, timestamp } = record;
        history.push(ModificationRecord { cycle: *cycle, proposal: copy_proposal(proposal)?,
            status: match status { ModificationStatus::Applied => ModificationStatus::Applied,
                ModificationStatus::Rejected => ModificationStatus::Rejected,
                ModificationStatus::Reverted => ModificationStatus::Reverted },
            timestamp: *timestamp });
    }
    let SelfMod { history: _, cooldown, last_mod_cycle, pain_threshold, negative_streak, whiteboard_mode } = source;
    let copy = SelfMod { history, cooldown: *cooldown, last_mod_cycle: *last_mod_cycle,
        pain_threshold: *pain_threshold, negative_streak: *negative_streak, whiteboard_mode: *whiteboard_mode };
    if heap(&copy)? != needed || !same_organ(source, &copy) { return Err(C1SelfModFault::Values); }
    Ok(copy)
}
fn same_proposal(a: &Modification, b: &Modification) -> bool {
    match (a, b) {
        (Modification::None, Modification::None) | (Modification::ResetGateBias, Modification::ResetGateBias) => true,
        (Modification::PlasticityBurst { factor: a }, Modification::PlasticityBurst { factor: b }) => a.to_bits() == b.to_bits(),
        (Modification::PruneWeakDirection { dir_index: a }, Modification::PruneWeakDirection { dir_index: b }) => a == b,
        (Modification::AdjustMyelinThreshold { new_threshold: a }, Modification::AdjustMyelinThreshold { new_threshold: b }) => a.to_bits() == b.to_bits(),
        (Modification::ApplyPrimitive { primitive_name: a }, Modification::ApplyPrimitive { primitive_name: b }) => a.as_bytes() == b.as_bytes() && a.capacity() == b.capacity(),
        _ => false,
    }
}
fn same_organ(a: &SelfMod, b: &SelfMod) -> bool {
    let SelfMod { history, cooldown, last_mod_cycle, pain_threshold, negative_streak, whiteboard_mode } = a;
    history.len() == b.history.len() && history.capacity() == b.history.capacity()
        && history.iter().zip(&b.history).all(|(a, b)| a.cycle == b.cycle
            && same_proposal(&a.proposal, &b.proposal) && a.status == b.status && a.timestamp == b.timestamp)
        && *cooldown == b.cooldown && *last_mod_cycle == b.last_mod_cycle
        && *pain_threshold == b.pain_threshold && *negative_streak == b.negative_streak
        && *whiteboard_mode == b.whiteboard_mode
}

impl C1SelfModCheckpoint {
    pub(crate) fn capture_at_c93(live: &SelfMod, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1SelfModFault::Cycle); }
        let anchor = live.history.first().map(|r| r.timestamp);
        let saved = copy_organ(live, anchor, grant)?;
        let heap_request = heap(&saved)?;
        Ok(Self { owner: live, saved, anchor, heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    pub(crate) fn image_bytes(&self) -> Result<usize> { encode(&self.saved, self.anchor, Mode::Count) }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        encode(&self.saved, self.anchor, Mode::Write(out))?;
        Ok(out)
    }
    fn check_owner(&self, live: &SelfMod) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live) { return Err(C1SelfModFault::Owner); }
        Ok(())
    }
    pub(crate) fn current_image_bytes(&self, live: &SelfMod) -> Result<usize> {
        self.check_owner(live)?;
        encode(live, self.anchor, Mode::Count)
    }
    pub(crate) fn current_image<'out>(&self, live: &SelfMod, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.check_owner(live)?;
        encode(live, self.anchor, Mode::Write(out))?;
        Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &SelfMod) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'out>(&self, live: &SelfMod, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        self.check_owner(live)?;
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != 1 {
            return Err(C1SelfModFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1SMFR01")?;
        header.word(self.heap_request)?; header.word(current)?; header.word(saved)?;
        header.finish()?;
        let (now, before) = values.split_at_mut(current);
        encode(live, self.anchor, Mode::Write(now))?;
        encode(&self.saved, self.anchor, Mode::Write(before))?;
        identities[0] = self.owner as usize;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &SelfMod, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1SelfModFault::Cycle); }
        self.matches(live)
    }
    fn matches(&self, live: &SelfMod) -> Result<()> {
        self.check_owner(live)?;
        encode(live, self.anchor, Mode::Count)?;
        if !same_organ(&self.saved, live) { return Err(C1SelfModFault::Values); }
        Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedSelfMod<'_>> {
        encode(&self.saved, self.anchor, Mode::Compare(section))?;
        let values = copy_organ(&self.saved, self.anchor, grant)?;
        Ok(C1StagedSelfMod { baseline: self, values })
    }
}
impl<'a> C1StagedSelfMod<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.baseline.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut SelfMod, cycle: usize) -> Result<C1BoundSelfModRestore<'a>> {
        if cycle != 95 { return Err(C1SelfModFault::Cycle); }
        self.baseline.check_owner(target)?;
        // Never select a fresh anchor from a changed live history. A new clock
        // write after an empty baseline cannot be normalized away by restore.
        encode(target, self.baseline.anchor, Mode::Count)?;
        heap(target)?;
        Ok(C1BoundSelfModRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundSelfModRestore<'_> {
    /// Common partial-commit guard owns failure handling. No local rollback,
    /// native modification, clock read or allocation occurs in this method.
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.target)?;
        encode(self.target, self.baseline.anchor, Mode::Count)?;
        heap(self.target)?;
        encode(&self.values, self.baseline.anchor, Mode::Count)?;
        if !same_organ(&self.baseline.saved, &self.values) { return Err(C1SelfModFault::Values); }
        let SelfMod { history, cooldown, last_mod_cycle, pain_threshold, negative_streak, whiteboard_mode } = self.values;
        self.target.history = history;
        self.target.cooldown = cooldown;
        self.target.last_mod_cycle = last_mod_cycle;
        self.target.pain_threshold = pain_threshold;
        self.target.negative_streak = negative_streak;
        self.target.whiteboard_mode = whiteboard_mode;
        self.baseline.matches(self.target)
    }
}

#[cfg(test)]
mod tests;
